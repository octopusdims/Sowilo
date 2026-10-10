#include "manifold_mapped_scene.hpp"
namespace {
using namespace sowilo::test::manifold_fixture;
std::vector<Vec3> render(Device &device, const HostScene &host, unsigned trials, unsigned spp, bool statistics = false,
                         bool split = false, unsigned queue_budget = 64u * 1024u * 1024u, unsigned width = 8u,
                         unsigned height = 8u) {
    const auto scene = upload_scene(device, host);
    RenderSettings settings{
        .seed = 92717, .depth = 2, .mnee = true, .manifold_method = ManifoldMethod::Sms, .sms_trial_batch = trials};
    settings.volume_statistics = statistics;
    const bool mapped = !host.textures.empty();
    if (mapped) settings.aovs = aov_bit(Aov::Ng) | aov_bit(Aov::Ns) | aov_bit(Aov::NsRaw);
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator integrator(device, scene, resources, width, height, settings, {}, queue_budget);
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
    check(queue.dispatches >= 2u, "production rendering finishes scheduled dispatches");
    // A final tile (or final one-sample submission) may have no successful
    // inverse job at all. Count actual inverse resumptions over the entire
    // image, separately from sample-prefix retries.
    // Every other schedule is compared bit-for-bit against this one-trial run.
    if (trials == 1u)
        check(queue.dispatches > 2u && queue.inverse_resume_dispatches > 0u,
              "production inverse estimation actually resumes over dispatch boundaries");
    std::cout << "dispatches=" << queue.dispatches << " jobs=" << queue.inverse_jobs
              << " mean_trials=" << (queue.inverse_jobs ? double(queue.inverse_trials) / queue.inverse_jobs : 0.)
              << " max_trials=" << queue.maximum_trials << " inverse_resumes=" << queue.inverse_resume_dispatches
              << std::endl;
    const auto film = integrator.film();
    std::vector<Vec3> saved_aovs;
    if (mapped)
        for (auto aov : {Aov::Ng, Aov::Ns, Aov::NsRaw}) {
            const auto image = integrator.aov(aov);
            for (std::size_t i = 0; i < image.sums().size(); ++i) saved_aovs.push_back(image.average(i));
        }
    const auto prior_view = integrator.gpu_film();
    const bool striped = queue_budget < width * height * spp * settings.depth * 3u * 16u;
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
    if (!mapped) radiance_near(mean, quadrature(), "production SMS energy against virtual-image quadrature", .06);
    if (mapped) {
        std::size_t offset = 0;
        for (auto aov : {Aov::Ng, Aov::Ns, Aov::NsRaw}) {
            const auto image = integrator.aov(aov);
            for (std::size_t i = 0; i < image.sums().size(); ++i) {
                const auto a = saved_aovs[offset++], b = image.average(i);
                check(a.x == b.x && a.y == b.y && a.z == b.z, "cancellation preserves published AOVs");
                values.push_back(b);
            }
        }
    }
    return values;
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        check(device.capabilities().ray_tracing, "SMS tests require ray queries");
        const bool mapped = argc > 2 && std::string_view{argv[2]} == "mapped";
        const auto host = mapped ? mapped_glass_scene(0u) : two_mirrors();
        const auto spp = mapped ? 8u : 32u;
        const auto width = mapped ? 11u : 8u, height = mapped ? 7u : 8u;
        auto run = [&](unsigned trials, bool statistics = false, bool split = false,
                       unsigned budget = 64u * 1024u * 1024u) {
            return render(device, host, trials, spp, statistics, split, budget, width, height);
        };
        const auto a = run(1u);
        const auto b = run(8u);
        for (std::size_t i = 0; i < a.size(); ++i)
            check(a[i].x == b[i].x && a[i].y == b[i].y && a[i].z == b[i].z,
                  "queue batching preserves every completed pixel bit for bit");
        // Three-row strips leave a shorter final strip and reuse job slots
        // with the same absolute sample indices but different global pixels.
        const unsigned three_rows = 3u * width * spp * 2u * 3u * 16u;
        for (const auto variant :
             {run(8u, true), run(8u, false, true), run(8u, false, false, three_rows), run(8u, true, false, three_rows)})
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
