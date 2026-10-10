#include "manifold_test_scene.hpp"
namespace {
using namespace sowilo::test::manifold_fixture;
std::vector<Vec3> render(Device &device, const HostScene &host, unsigned trials, unsigned spp) {
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{
        .seed = 92717, .depth = 2, .mnee = true, .manifold_method = ManifoldMethod::Sms, .sms_trial_batch = trials};
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator integrator(device, scene, resources, 8, 8, settings);
    integrator.submit_batch(1u);
    check(integrator.completed_spp() == 0u, "pending samples remain unpublished");
    check(integrator.cancel_pending_batch(), "SMS batch cancellation drains one dispatch");
    check(integrator.completed_spp() == 0u, "cancellation does not publish the candidate film");
    const auto stats = integrator.render_batch(spp);
    check(integrator.completed_spp() == spp, "all samples complete after queue drain");
    check(integrator.numerical_failure_pixels() == 0u, "SMS render has no numerical failure");
    const auto queue = integrator.sms_statistics();
    check(queue.dispatches > 2u && queue.inverse_jobs > 0u && queue.maximum_trials > trials,
          "production inverse estimation actually resumes over dispatch boundaries");
    std::cout << "dispatches=" << queue.dispatches << " jobs=" << queue.inverse_jobs
              << " mean_trials=" << double(queue.inverse_trials) / queue.inverse_jobs
              << " max_trials=" << queue.maximum_trials << std::endl;
    const auto film = integrator.film();
    Vec3 sum{};
    std::vector<Vec3> values;
    for (std::size_t i = 0; i < film.sums().size(); ++i) {
        values.push_back(film.average(i));
        sum = sum + values.back();
    }
    const auto mean = sum / static_cast<float>(values.size());
    std::cout << "trials=" << trials << " mean=" << mean.x << ',' << mean.y << ',' << mean.z << std::endl;
    radiance_near(mean, quadrature(), "production SMS energy against virtual-image quadrature", .06);
    return values;
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        check(device.capabilities().ray_tracing, "SMS tests require ray queries");
        const auto host = two_mirrors();
        const auto a = render(device, host, 1u, 32u);
        const auto b = render(device, host, 8u, 32u);
        for (std::size_t i = 0; i < a.size(); ++i)
            check(a[i].x == b[i].x && a[i].y == b[i].y && a[i].z == b[i].z,
                  "queue batching preserves every completed pixel bit for bit");
        std::cout << "production SMS tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
