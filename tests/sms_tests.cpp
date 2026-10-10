#include "manifold_test_scene.hpp"
namespace {
using namespace sowilo::test::manifold_fixture;
std::vector<Vec3> render(Device &device, const HostScene &host, unsigned trials, unsigned spp, bool statistics = false,
                         bool split = false, unsigned queue_budget = 64u * 1024u * 1024u) {
    const auto scene = upload_scene(device, host);
    RenderSettings settings{
        .seed = 92717, .depth = 2, .mnee = true, .manifold_method = ManifoldMethod::Sms, .sms_trial_batch = trials};
    settings.volume_statistics = statistics;
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator integrator(device, scene, resources, 8, 8, settings, {}, queue_budget);
    integrator.submit_batch(1u);
    check(integrator.completed_spp() == 0u, "pending samples remain unpublished");
    check(integrator.cancel_pending_batch(), "SMS batch cancellation drains one dispatch");
    check(integrator.completed_spp() == 0u, "cancellation does not publish the candidate film");
    if (split)
        for (unsigned i = 0; i < spp; ++i) (void)integrator.render_batch(1u);
    else
        (void)integrator.render_batch(spp);
    check(integrator.completed_spp() == spp, "all samples complete after queue drain");
    check(integrator.numerical_failure_pixels() == 0u, "SMS render has no numerical failure");
    const auto queue = integrator.sms_statistics();
    check(queue.queue_capacity_bytes <= queue_budget, "image strips bound the queue allocation in this fixture");
    check(queue.dispatches > 2u && queue.inverse_jobs > 0u && (split || queue.maximum_trials > trials),
          "production inverse estimation actually resumes over dispatch boundaries");
    std::cout << "dispatches=" << queue.dispatches << " jobs=" << queue.inverse_jobs
              << " mean_trials=" << double(queue.inverse_trials) / queue.inverse_jobs
              << " max_trials=" << queue.maximum_trials << std::endl;
    const auto film = integrator.film();
    const auto prior_view = integrator.gpu_film();
    const bool striped = queue_budget < 8u * 8u * spp * settings.depth * 3u * 16u;
    integrator.submit_batch(striped ? spp : 1u);
    if (striped) {
        while (integrator.sms_statistics().completed_image_rows == 0u)
            check(!integrator.wait_batch_for(std::chrono::milliseconds{1}),
                  "a completed strip does not publish a whole batch");
        check(integrator.completed_spp() == spp, "finished strips remain unpublished before cancellation");
    }
    check(!prior_view.valid(), "new submissions invalidate earlier film views");
    check(integrator.cancel_pending_batch(), "cancel a batch after completed samples");
    check(integrator.completed_spp() == spp && integrator.gpu_film().valid() && !prior_view.valid(),
          "cancellation restores the prior published film with a fresh validity token");
    const auto restored = integrator.film();
    for (std::size_t i = 0; i < film.sums().size(); ++i) {
        const auto a = film.average(i), b = restored.average(i);
        check(a.x == b.x && a.y == b.y && a.z == b.z, "cancelled work leaves the completed film unchanged");
    }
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
        // Three-row strips leave a shorter final strip and reuse job slots
        // with the same absolute sample indices but different global pixels.
        constexpr unsigned three_rows = 3u * 8u * 32u * 2u * 3u * 16u;
        for (const auto variant : {render(device, host, 8u, 32u, true), render(device, host, 8u, 32u, false, true),
                                   render(device, host, 8u, 32u, false, false, three_rows),
                                   render(device, host, 8u, 32u, true, false, three_rows)})
            for (std::size_t i = 0; i < a.size(); ++i)
                check(a[i].x == variant[i].x && a[i].y == variant[i].y && a[i].z == variant[i].z,
                      "caching, sample batches and image strips preserve every pixel bit for bit");
        std::cout << "production SMS tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
