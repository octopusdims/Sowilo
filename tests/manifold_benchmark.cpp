#include "manifold_curved_scene.hpp"
#include "app/render_session.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iomanip>
namespace {
using namespace sowilo::test::manifold_fixture;
using Json = nlohmann::json;
struct Method {
    const char *name;
    bool enabled;
    ManifoldMethod method;
    unsigned seeds;
};
constexpr Method methods[]{{"pt", false, ManifoldMethod::Mnee, 16},
                           {"mnee_4", true, ManifoldMethod::Mnee, 4},
                           {"mnee_16", true, ManifoldMethod::Mnee, 16},
                           {"sms", true, ManifoldMethod::Sms, 16}};
RenderSettings settings(Method method, unsigned seed, bool curved = false) {
    return {.seed = seed,
            .depth = curved ? 3u : 2u,
            .mnee = method.enabled,
            .manifold_seed_points = method.seeds,
            .manifold_method = method.method,
            .sms_trial_batch = 8};
}
HostScene fixture(bool glass) {
    auto host = two_mirrors();
    if (glass) {
        host.materials[0].kind = MaterialKind::Dielectric;
        host.materials[0].ior = 1.5f;
    }
    host.meshes.push_back(make_quad_mesh({-.3f, -.3f, 1}, {.3f, -.3f, 1}, {.3f, .3f, 1}, {-.3f, .3f, 1}));
    host.instances.push_back({.name = "direct blocker", .mesh_index = 4, .material_index = 2});
    return host;
}
struct Timing {
    double cpu{};
    std::optional<double> gpu{0.};
};
void advance(MegaPathIntegrator &integrator, unsigned target, AutoBatchPolicy &policy, Timing &time) {
    while (integrator.completed_spp() < target) {
        const auto batch = integrator.render_batch(policy.next(target - integrator.completed_spp()));
        policy.observe(batch);
        time.cpu += batch.cpu_ms;
        if (time.gpu && batch.gpu_ms)
            *time.gpu += *batch.gpu_ms;
        else
            time.gpu.reset();
    }
}
Json measure(MegaPathIntegrator &integrator, Vec3 reference, const Timing &elapsed) {
    const auto film = integrator.film();
    double mse = 0.;
    Vec3 mean{};
    for (std::size_t i = 0; i < film.sums().size(); ++i) {
        const auto v = film.average(i), d = v - reference;
        mean = mean + v;
        mse += (d.x * d.x + d.y * d.y + d.z * d.z) / 3.;
    }
    mean = mean / static_cast<float>(film.sums().size());
    const auto queue = integrator.sms_statistics();
    return {{"spp", integrator.completed_spp()},
            {"sample_ms", elapsed.cpu},
            {"gpu_ms", elapsed.gpu ? Json(*elapsed.gpu) : Json(nullptr)},
            {"compile_ms", integrator.compile_ms()},
            {"mean", {mean.x, mean.y, mean.z}},
            {"mse", mse / film.sums().size()},
            {"queue_dispatches", queue.dispatches},
            {"queue_bytes", queue.queue_capacity_bytes},
            {"last_batch_inverse_jobs", queue.inverse_jobs},
            {"last_batch_trials", queue.inverse_trials},
            {"last_batch_max_trials", queue.maximum_trials}};
}
std::pair<Vec3, Json> sampled_reference(Device &device, const HostScene &host, const GpuScene &scene, bool curved) {
    std::vector<Vec3> means;
    Json runs = Json::array();
    for (unsigned i = 0; i < 4; ++i) {
        const auto config = settings(methods[0], 719221u + i * 15485863u, curved);
        const auto resources = prepare_render_resources(device, host, config);
        MegaPathIntegrator integrator(device, scene, resources, 8, 8, config);
        AutoBatchPolicy policy{false};
        Timing elapsed;
        advance(integrator, 262144u, policy, elapsed);
        auto result = measure(integrator, {}, elapsed);
        result.erase("mse"); // No ground truth is supplied to this reference render.
        const auto &mean = result["mean"];
        means.push_back({mean[0].get<float>(), mean[1].get<float>(), mean[2].get<float>()});
        runs.push_back({{"seed", config.seed}, {"measurement", result}});
        std::cout << "reference seed=" << config.seed << " ms=" << elapsed.cpu << std::endl;
    }
    Vec3 mean{};
    for (const auto v : means) mean = mean + v;
    mean = mean / float(means.size());
    Vec3 variance{};
    for (const auto v : means) {
        const auto d = v - mean;
        variance = variance + Vec3{d.x * d.x, d.y * d.y, d.z * d.z};
    }
    const auto denominator = double(means.size() * (means.size() - 1u));
    return {
        mean,
        {{"method", "independent high-sample PT"},
         {"runs", runs},
         {"standard_error",
          {std::sqrt(variance.x / denominator), std::sqrt(variance.y / denominator),
           std::sqrt(variance.z / denominator)}},
         {"note",
          "Tiny orthographic footprint; reference averages four independent 8x8 renders. Standard errors describe reference uncertainty, not an exact integral."}}};
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 3)
            throw std::invalid_argument(
                "usage: sowilo_manifold_benchmark backend output.json [method|all] [label|-] [metal|glass|curved|rough_metal|rough_glass]");
        if (argc > 3 && std::string_view{argv[3]} != "all" &&
            std::none_of(std::begin(methods), std::end(methods),
                         [&](const auto &m) { return std::string_view{argv[3]} == m.name; }))
            throw std::invalid_argument("unknown benchmark method");
        if (argc > 5 && std::string_view{argv[5]} != "metal" && std::string_view{argv[5]} != "glass" &&
            std::string_view{argv[5]} != "curved" && std::string_view{argv[5]} != "rough_metal" &&
            std::string_view{argv[5]} != "rough_glass")
            throw std::invalid_argument("unknown benchmark scene");
        auto device = sowilo::test::device(argv[1]);
        Json report{
            {"device", device.name()},
            {"width", 8},
            {"height", 8},
            {"note",
             "Calibrated fixed sample counts from a separate pilot; actual times reported. mnee_4 is the enhanced solver with four surface seeds, not the historical five-point binary."},
            {"batch_policy", "RenderSession headless adaptive"},
            {"complete", false},
            {"runs", Json::array()}};
        auto save = [&] {
            std::ofstream output(argv[2]);
            output << report.dump(2) << '\n';
            if (!output) throw std::runtime_error("failed to write benchmark results");
        };
        save();
        for (const std::string scene_name : {"metal", "glass", "curved", "rough_metal", "rough_glass"}) {
            if (argc > 5 ? scene_name != argv[5] : scene_name != "metal" && scene_name != "glass") continue;
            const bool curved = scene_name == "curved", glass = scene_name == "glass" || scene_name == "rough_glass";
            const bool rough = scene_name.starts_with("rough_");
            auto host = curved ? curved_glass() : fixture(glass);
            if (rough) {
                host.materials[0].u_roughness = .15f;
                host.materials[0].v_roughness = .3f;
                host.materials[0].remap_roughness = false;
            }
            if (curved) {
                host.camera = {{.01f, 0, .15f}, {.01f, 0, .1f}, {0, 1, 0}};
                host.camera.kind = CameraKind::Orthographic;
                host.camera.orthographic_scale = 1e-5f;
            }
            const auto scene = upload_scene(device, host);
            auto reference = quadrature(glass, false);
            if (curved || rough) {
                auto measured = sampled_reference(device, host, scene, curved);
                reference = measured.first;
                report["reference_metadata"] = measured.second;
            }
            for (const auto method : methods) {
                if (argc > 3 && std::string_view{argv[3]} != "all" && std::string_view{argv[3]} != method.name)
                    continue;
                const auto pilot_settings = settings(method, 190731, curved);
                const auto pilot_resources = prepare_render_resources(device, host, pilot_settings);
                MegaPathIntegrator pilot(device, scene, pilot_resources, 8, 8, pilot_settings);
                AutoBatchPolicy pilot_policy{false};
                Timing first_launch, warm, calibration;
                advance(pilot, 1u, pilot_policy, first_launch);
                advance(pilot, 64u, pilot_policy, warm);
                advance(pilot, 128u, pilot_policy, calibration);
                Json calibrations = Json::array({{{"spp", 64u}, {"cpu_ms", calibration.cpu}}});
                // Driver first-use costs can remain after Device::compile.
                // Every measured run starts cold too, so reserve the pilot's
                // estimated launch overhead rather than budgeting all 500 ms
                // from warm throughput alone.
                const auto launch_overhead = std::max(0., first_launch.cpu - calibration.cpu / 64.);
                const auto sample_budget = std::max(1., 500. - launch_overhead);
                auto target = static_cast<unsigned>(std::clamp(sample_budget / calibration.cpu * 64., 1., 65536.));
                // Recalibrate at the actual workload size. A short 64-sample
                // timing badly predicts queue tails and adaptive batch overhead.
                for (unsigned pass = 0; pass < 2; ++pass) {
                    AutoBatchPolicy policy{false};
                    calibration = {};
                    advance(pilot, pilot.completed_spp() + target, policy, calibration);
                    calibrations.push_back({{"spp", target}, {"cpu_ms", calibration.cpu}});
                    target = static_cast<unsigned>(std::clamp(target * sample_budget / calibration.cpu, 1., 65536.));
                }
                for (unsigned seed = 1; seed <= 8; ++seed) {
                    const auto config = settings(method, 92717u * seed + 137u, curved);
                    const auto resources = prepare_render_resources(device, host, config);
                    MegaPathIntegrator integrator(device, scene, resources, 8, 8, config);
                    Timing elapsed;
                    AutoBatchPolicy policy{false};
                    Json run{{"scene", scene_name},
                             {"method", argc > 4 && std::string_view{argv[4]} != "-" ? argv[4] : method.name},
                             {"depth", config.depth},
                             {"seed", config.seed},
                             {"reference", {reference.x, reference.y, reference.z}},
                             {"target_ms", 500.},
                             {"pilot_first_launch_ms", first_launch.cpu},
                             {"estimated_launch_overhead_ms", launch_overhead},
                             {"calibrations", calibrations},
                             {"calibration_ms", calibration.cpu}};
                    advance(integrator, std::min(128u, target), policy, elapsed);
                    if (target <= 128u) run["calibrated_time"] = measure(integrator, reference, elapsed);
                    if (target >= 128u) run["equal_samples"] = measure(integrator, reference, elapsed);
                    advance(integrator, std::max(128u, target), policy, elapsed);
                    if (target < 128u) run["equal_samples"] = measure(integrator, reference, elapsed);
                    if (target > 128u) run["calibrated_time"] = measure(integrator, reference, elapsed);
                    report["runs"].push_back(run);
                    save();
                    std::cout << scene_name << ' ' << method.name << " seed=" << seed << " spp=" << target
                              << " ms=" << run["calibrated_time"]["sample_ms"] << std::endl;
                }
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
