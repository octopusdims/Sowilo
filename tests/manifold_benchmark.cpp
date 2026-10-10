#include "manifold_test_scene.hpp"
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
RenderSettings settings(Method method, unsigned seed) {
    return {.seed = seed,
            .depth = 2,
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
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 3) throw std::invalid_argument("usage: sowilo_manifold_benchmark backend output.json");
        auto device = sowilo::test::device(argv[1]);
        Json report{
            {"device", device.name()},
            {"width", 8},
            {"height", 8},
            {"note",
             "Calibrated fixed sample counts from a separate pilot; actual times reported. mnee_4 is the enhanced solver with four surface seeds, not the historical five-point binary."},
            {"batch_policy", "RenderSession headless adaptive"},
            {"runs", Json::array()}};
        for (bool glass : {false, true}) {
            const auto host = fixture(glass);
            const auto scene = upload_scene(device, host);
            const auto reference = quadrature(glass, false);
            for (const auto method : methods) {
                if (argc > 3 && std::string_view{argv[3]} != method.name) continue;
                const auto pilot_settings = settings(method, 190731);
                const auto pilot_resources = prepare_render_resources(device, host, pilot_settings);
                MegaPathIntegrator pilot(device, scene, pilot_resources, 8, 8, pilot_settings);
                AutoBatchPolicy pilot_policy{false};
                Timing warm, calibration;
                advance(pilot, 64u, pilot_policy, warm);
                advance(pilot, 128u, pilot_policy, calibration);
                const auto target = static_cast<unsigned>(std::clamp(500. / calibration.cpu * 64., 1., 65536.));
                for (unsigned seed = 1; seed <= 8; ++seed) {
                    const auto config = settings(method, 92717u * seed + 137u);
                    const auto resources = prepare_render_resources(device, host, config);
                    MegaPathIntegrator integrator(device, scene, resources, 8, 8, config);
                    Timing elapsed;
                    AutoBatchPolicy policy{false};
                    Json run{{"scene", glass ? "glass" : "metal"},
                             {"method", argc > 4 ? argv[4] : method.name},
                             {"seed", config.seed},
                             {"reference", {reference.x, reference.y, reference.z}},
                             {"target_ms", 500.},
                             {"calibration_ms", calibration.cpu}};
                    advance(integrator, std::min(128u, target), policy, elapsed);
                    if (target <= 128u) run["calibrated_time"] = measure(integrator, reference, elapsed);
                    if (target >= 128u) run["equal_samples"] = measure(integrator, reference, elapsed);
                    advance(integrator, std::max(128u, target), policy, elapsed);
                    if (target < 128u) run["equal_samples"] = measure(integrator, reference, elapsed);
                    if (target > 128u) run["calibrated_time"] = measure(integrator, reference, elapsed);
                    report["runs"].push_back(run);
                    std::ofstream(argv[2]) << report.dump(2) << '\n';
                    std::cout << (glass ? "glass" : "metal") << ' ' << method.name << " seed=" << seed
                              << " spp=" << target << " ms=" << run["calibrated_time"]["sample_ms"] << std::endl;
                }
            }
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
