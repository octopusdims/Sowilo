#include "manifold_mapped_scene.hpp"
#include "manifold_curved_scene.hpp"
#include "app/render_session.hpp"
#include <nlohmann/json.hpp>
#include <fstream>

namespace {
using namespace sowilo::test::manifold_fixture;
using Json = nlohmann::json;
struct Method {
    const char *name;
    bool enabled;
    ManifoldMethod method;
    unsigned seeds;
};
constexpr Method methods[]{{"pt", false, ManifoldMethod::Mnee, 16u},
                           {"mnee_4", true, ManifoldMethod::Mnee, 4u},
                           {"mnee_16", true, ManifoldMethod::Mnee, 16u},
                           {"sms", true, ManifoldMethod::Sms, 16u}};
struct Timing {
    double cpu{};
    std::optional<double> gpu{0.};
};
void advance(MegaPathIntegrator &integrator, unsigned target, Timing &time) {
    AutoBatchPolicy policy{false};
    while (integrator.completed_spp() < target) {
        const auto batch = integrator.render_batch(policy.next(target - integrator.completed_spp()));
        policy.observe(batch);
        time.cpu += batch.cpu_ms;
        if (time.gpu && batch.gpu_ms)
            *time.gpu += *batch.gpu_ms;
        else
            time.gpu.reset();
    }
    check(integrator.numerical_failure_pixels() == 0u, "benchmark numerical failure");
}
std::vector<Vec3> pixels(MegaPathIntegrator &integrator) {
    const auto film = integrator.film();
    std::vector<Vec3> result;
    for (std::size_t i = 0; i < film.sums().size(); ++i) result.push_back(film.average(i));
    return result;
}
Vec3 mean(const std::vector<Vec3> &pixels) {
    Vec3 result{};
    for (const auto p : pixels) result = result + p;
    return result / float(pixels.size());
}
Json measure(MegaPathIntegrator &integrator, const std::vector<Vec3> &reference, const Timing &time) {
    const auto image = pixels(integrator);
    const auto average = mean(image);
    double mse = 0.;
    std::vector<std::pair<double, std::size_t>> pixel_errors;
    for (std::size_t i = 0; i < image.size(); ++i) {
        const auto d = image[i] - reference[i];
        const auto error = (double(d.x) * d.x + double(d.y) * d.y + double(d.z) * d.z) / 3.;
        mse += error;
        pixel_errors.emplace_back(error, i);
    }
    std::sort(pixel_errors.rbegin(), pixel_errors.rend());
    Json largest_errors = Json::array();
    double largest_error_sum = 0.;
    for (unsigned rank = 0; rank < std::min<std::size_t>(4u, pixel_errors.size()); ++rank) {
        const auto [error, i] = pixel_errors[rank];
        largest_error_sum += error;
        largest_errors.push_back({{"pixel", i},
                                  {"squared_error", error},
                                  {"value", {image[i].x, image[i].y, image[i].z}},
                                  {"reference", {reference[i].x, reference[i].y, reference[i].z}}});
    }
    const auto queue = integrator.sms_statistics();
    const auto &compilation = integrator.compilation_diagnostics();
    const auto &ir = compilation.preparation;
    return {{"spp", integrator.completed_spp()},
            {"sample_ms", time.cpu},
            {"gpu_ms", time.gpu ? Json(*time.gpu) : Json(nullptr)},
            {"compile_ms", integrator.compile_ms()},
            {"expanded_ir_nodes", ir.expanded.nodes},
            {"optimized_ir_nodes", ir.optimized.nodes},
            {"logical_private_bytes", ir.optimized.private_bytes},
            {"spirv_codegen_ms", compilation.spirv_codegen_and_validation_ms
                                     ? Json(*compilation.spirv_codegen_and_validation_ms)
                                     : Json(nullptr)},
            {"native_pipeline_creation_ms",
             compilation.native_pipeline_creation_ms ? Json(*compilation.native_pipeline_creation_ms) : Json(nullptr)},
            {"mean", {average.x, average.y, average.z}},
            {"mse", mse / image.size()},
            {"largest_four_error_fraction", mse > 0. ? largest_error_sum / mse : 0.},
            {"largest_error_pixels", largest_errors},
            {"queue_dispatches", queue.dispatches},
            {"inverse_resume_dispatches", queue.inverse_resume_dispatches},
            {"queue_bytes", queue.queue_capacity_bytes},
            {"last_batch_inverse_jobs", queue.inverse_jobs},
            {"last_batch_inverse_trials", queue.inverse_trials},
            {"last_batch_max_trials", queue.maximum_trials},
            {"last_batch_trial_histogram", queue.inverse_trial_histogram},
            {"session_inverse_jobs", queue.session_inverse_jobs},
            {"session_inverse_trials", queue.session_inverse_trials},
            {"session_maximum_trials", queue.session_maximum_trials},
            {"session_trial_histogram", queue.session_trial_histogram}};
}
HostScene fixture(std::string_view name) {
    if (name == "curved") {
        auto host = curved_glass();
        host.camera = {{0, -.2f, .25f}, {0, 0, .1f}, {0, 1, 0}};
        host.camera.kind = CameraKind::Orthographic;
        host.camera.orthographic_scale = .7f;
        return host;
    }
    unsigned variant;
    if (name == "normal")
        variant = 0u;
    else if (name == "bump")
        variant = 1u;
    else if (name == "roughness")
        variant = 2u;
    else if (name == "high_frequency")
        variant = 3u;
    else if (name == "combined")
        variant = 4u;
    else if (name == "mixed")
        variant = 5u;
    else
        throw std::invalid_argument("unknown image benchmark scene");
    auto host = mapped_glass_scene(variant);
    host.camera.orthographic_scale = name == "high_frequency" ? .5f : 2.f;
    return host;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 5)
            throw std::invalid_argument(
                "usage: sowilo_manifold_image_benchmark backend output.json scene source-revision [method|pt_sms|all] [side=32] [target-ms=1000] [equal-spp=8]");
        const std::string scene_name = argv[3], selected = argc > 5 ? argv[5] : "all";
        if (selected != "all" && selected != "pt_sms" &&
            std::none_of(std::begin(methods), std::end(methods),
                         [&](const auto &method) { return method.name == selected; }))
            throw std::invalid_argument("unknown method");
        const unsigned side = argc > 6 ? unsigned(std::stoul(argv[6])) : 32u;
        const double target_ms = argc > 7 ? std::stod(argv[7]) : 1000.;
        const unsigned equal_spp = argc > 8 ? unsigned(std::stoul(argv[8])) : 8u;
        // Cheap PT fixtures can exceed 65536 spp in the requested time. This
        // bounds pilot work only; pending inverse estimates always complete.
        constexpr double calibration_spp_limit = 1048576.;
        if (side == 0u || side > 256u || !std::isfinite(target_ms) || target_ms <= 0. || equal_spp == 0u)
            throw std::invalid_argument("invalid measurement parameters");
        auto device = sowilo::test::device(argv[1]);
        const auto host = fixture(scene_name);
        const auto depth = scene_name == "curved" ? 3u : 2u;
        const auto scene = upload_scene(device, host);
        auto settings = [&](Method method, unsigned seed) {
            return RenderSettings{.seed = seed,
                                  .depth = depth,
                                  .mnee = method.enabled,
                                  .manifold_seed_points = method.seeds,
                                  .manifold_method = method.method,
                                  .sms_trial_batch = 8u};
        };
        Json report{
            {"device", device.name()},
            {"width", side},
            {"height", side},
            {"equal_spp", equal_spp},
            {"calibration_spp_limit", unsigned(calibration_spp_limit)},
            {"implementation_commit", argv[4]},
            {"sms_allocation_probes",
             {{"smooth", sms_smooth_allocation_probes}, {"rough_or_mapped", sms_rough_allocation_probes}}},
            {"spatial_reference", true},
            {"complete", false},
            {"runs", Json::array()},
            {"reference_runs", Json::array()},
            {"note",
             "Spatial per-pixel reference, not a receiver-point integral. Fixed sample counts use an independent time pilot; incomplete inverse estimates are never discarded."}};
        auto save = [&] {
            std::ofstream output(argv[2]);
            output << report.dump(2) << '\n';
            if (!output) throw std::runtime_error("failed to save measurement");
        };
        save();
        std::vector<Vec3> reference(side * side);
        std::vector<Vec3> reference_means;
        for (unsigned seed = 0; seed < 4; ++seed) {
            const auto config = settings(methods[0], 719221u + seed * 15485863u);
            const auto resources = prepare_render_resources(device, host, config);
            MegaPathIntegrator integrator(device, scene, resources, side, side, config);
            Timing elapsed;
            advance(integrator, 32768u, elapsed);
            const auto image = pixels(integrator);
            for (std::size_t i = 0; i < image.size(); ++i) reference[i] = reference[i] + image[i] * .25f;
            reference_means.push_back(mean(image));
            auto result = measure(integrator, reference, elapsed);
            result.erase("mse");
            result.erase("largest_four_error_fraction");
            result.erase("largest_error_pixels");
            report["reference_runs"].push_back({{"seed", config.seed}, {"measurement", result}});
            save();
            std::cout << "reference " << seed << " ms=" << elapsed.cpu << std::endl;
        }
        const auto reference_mean = mean(reference);
        Vec3 variance{};
        for (const auto m : reference_means) {
            const auto d = m - reference_mean;
            variance = variance + Vec3{d.x * d.x, d.y * d.y, d.z * d.z};
        }
        report["reference_metadata"] = {
            {"method", "independent high-sample PT per pixel"},
            {"standard_error", {std::sqrt(variance.x / 12.), std::sqrt(variance.y / 12.), std::sqrt(variance.z / 12.)}},
            {"note",
             "Four independent 32768-spp images. The standard error is for image-average RGB; the finite per-pixel reference also contributes uncertainty to MSE."}};
        report["reference_pixels"] = Json::array();
        for (const auto p : reference) report["reference_pixels"].push_back({p.x, p.y, p.z});
        save();
        for (const auto method : methods) {
            if (selected == "pt_sms" ? (std::string_view{method.name} != "pt" && std::string_view{method.name} != "sms")
                                     : (selected != "all" && selected != method.name))
                continue;
            const auto pilot_settings = settings(method, 190731u);
            const auto resources = prepare_render_resources(device, host, pilot_settings);
            MegaPathIntegrator pilot(device, scene, resources, side, side, pilot_settings);
            Timing launch, warm;
            advance(pilot, 1u, launch);
            advance(pilot, 17u, warm);
            const auto overhead = std::max(0., launch.cpu - warm.cpu / 16.);
            const auto sample_budget = std::max(1., target_ms - overhead);
            auto target = unsigned(std::clamp(sample_budget * 16. / warm.cpu, 1., calibration_spp_limit));
            Json calibrations = Json::array();
            for (unsigned pass = 0; pass < 2; ++pass) {
                Timing elapsed;
                advance(pilot, pilot.completed_spp() + target, elapsed);
                calibrations.push_back({{"spp", target}, {"cpu_ms", elapsed.cpu}});
                target = unsigned(std::clamp(target * sample_budget / elapsed.cpu, 1., calibration_spp_limit));
            }
            for (unsigned seed = 1; seed <= 8; ++seed) {
                const auto config = settings(method, 92717u * seed + 137u);
                const auto resources = prepare_render_resources(device, host, config);
                MegaPathIntegrator integrator(device, scene, resources, side, side, config);
                Timing elapsed;
                Json row{{"scene", scene_name},
                         {"method", method.name},
                         {"depth", depth},
                         {"seed", config.seed},
                         {"reference", {reference_mean.x, reference_mean.y, reference_mean.z}},
                         {"target_ms", target_ms},
                         {"pilot_first_launch_ms", launch.cpu},
                         {"estimated_launch_overhead_ms", overhead},
                         {"calibrations", calibrations}};
                advance(integrator, std::min(equal_spp, target), elapsed);
                if (target <= equal_spp) row["calibrated_time"] = measure(integrator, reference, elapsed);
                if (target >= equal_spp) row["equal_samples"] = measure(integrator, reference, elapsed);
                advance(integrator, std::max(equal_spp, target), elapsed);
                if (target < equal_spp) row["equal_samples"] = measure(integrator, reference, elapsed);
                if (target > equal_spp) row["calibrated_time"] = measure(integrator, reference, elapsed);
                report["runs"].push_back(row);
                save();
                std::cout << method.name << " seed=" << seed << " spp=" << target
                          << " ms=" << row["calibrated_time"]["sample_ms"] << std::endl;
            }
        }
        report["complete"] = true;
        save();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
