#include "film_snapshot.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "volume/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {
using namespace sowilo;
using sowilo::test::require;
constexpr unsigned width = 4, height = 4, samples = 32;
constexpr std::array aovs{Aov::Shadow, Aov::Ng, Aov::Ns, Aov::NsRaw};
constexpr auto aov_mask = aov_bit(Aov::Shadow) | aov_bit(Aov::Ng) | aov_bit(Aov::Ns) | aov_bit(Aov::NsRaw);

void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
// Host diagnostics only: these clocks and observers consume no sampler state
// and add no GPU submissions. Host waits are never reported as GPU timings.
class HostStage {
    std::string name_;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    bool finished_{};

  public:
    explicit HostStage(std::string name) : name_(std::move(name)) {
        std::cout << "host stage=" << name_ << " started" << std::endl;
    }
    void finish() {
        const auto milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
        std::cout << "host stage=" << name_ << " wall_ms=" << milliseconds << " completed" << std::endl;
        finished_ = true;
    }
    ~HostStage() {
        if (!finished_) {
            try {
                const auto milliseconds =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
                std::cout << "host stage=" << name_ << " wall_ms=" << milliseconds << " interrupted" << std::endl;
            } catch (...) {
            }
        }
    }
};
PreparationObserver preparation_progress(std::string label) {
    return [label = std::move(label)](std::string_view phase, std::optional<double> milliseconds, bool interrupted) {
        std::cout << "host preparation=" << label << '/' << phase;
        if (milliseconds)
            std::cout << " wall_ms=" << *milliseconds << (interrupted ? " interrupted" : " completed");
        else
            std::cout << " started";
        std::cout << std::endl;
    };
}
MegaPathIntegrator construct_integrator(runes::Device &device, const GpuScene &geometry,
                                        const RenderResources &resources, const RenderSettings &settings,
                                        const std::string &label) {
    HostStage stage(label + "/construct-integrator");
    const auto observer = preparation_progress(label);
    MegaPathIntegrator result(device, geometry, resources, width, height, settings, observer);
    std::cout << "host construction=" << label << " device_compile_ms=" << result.compile_ms() << std::endl;
    const auto &diagnostics = result.compilation_diagnostics();
    std::cout << "host compilation=" << label << " backend_cache_hit=" << diagnostics.backend_cache_hit;
    if (diagnostics.specialization_cache_hit)
        std::cout << " specialization_cache_hit=" << *diagnostics.specialization_cache_hit;
    if (diagnostics.native_pipeline_creation_ms)
        std::cout << " native_pipeline_ms=" << *diagnostics.native_pipeline_creation_ms;
    std::cout << std::endl;
    stage.finish();
    return result;
}
void batch_progress(const BatchStatistics &batch, const std::string &label) {
    std::cout << "host batch=" << label << " first_sample=" << batch.first_sample << " count=" << batch.sample_count
              << " completed_spp=" << batch.completed_spp << " submission_cpu_ms=" << batch.cpu_ms
              << " backend_elapsed_ms=" << batch.elapsed_ms << " sampling_gpu_ms=";
    if (batch.gpu_ms)
        std::cout << *batch.gpu_ms;
    else
        std::cout << "unavailable";
    std::cout << std::endl;
}
BatchStatistics render_batch(runes::Device &, MegaPathIntegrator &integrator, unsigned count, const std::string &label,
                             runes::ThreadgroupSize group = {8, 8, 1}) {
    HostStage stage(label + "/render-batch");
    const auto result = integrator.render_batch(count, group);
    batch_progress(result, label);
    stage.finish();
    return result;
}
bool same_bits(Vec3 a, Vec3 b) {
    return std::bit_cast<std::uint32_t>(a.x) == std::bit_cast<std::uint32_t>(b.x) &&
           std::bit_cast<std::uint32_t>(a.y) == std::bit_cast<std::uint32_t>(b.y) &&
           std::bit_cast<std::uint32_t>(a.z) == std::bit_cast<std::uint32_t>(b.z);
}
void same_film(const Film &a, const Film &b, const std::string &message) {
    check(a.width() == b.width() && a.height() == b.height() && a.samples_per_pixel() == b.samples_per_pixel() &&
              a.sums().size() == b.sums().size(),
          message + " metadata");
    for (std::size_t i = 0; i != a.sums().size(); ++i) {
        check(finite(a.sums()[i]) && finite(b.sums()[i]) && same_bits(a.sums()[i], b.sums()[i]),
              message + " leading sum at pixel " + std::to_string(i));
        check(finite(a.residual(i)) && finite(b.residual(i)) && same_bits(a.residual(i), b.residual(i)),
              message + " compensated residual at pixel " + std::to_string(i));
        check(same_bits(a.average(i), b.average(i)), message + " resolved average at pixel " + std::to_string(i));
    }
}
bool same_statistics(const VolumeStatistics &a, const VolumeStatistics &b) {
    return a.coefficient_queries == b.coefficient_queries && a.emission_queries == b.emission_queries &&
           a.intervals == b.intervals && a.direct_attempts == b.direct_attempts &&
           a.direct_tracking_events == b.direct_tracking_events && a.direct_connections == b.direct_connections;
}
bool positive_image(const Film &film) {
    for (std::size_t i = 0; i != film.sums().size(); ++i) {
        const auto value = film.average(i);
        if (value.x > 0.f || value.y > 0.f || value.z > 0.f) return true;
    }
    return false;
}

HostScene fixture(bool rayleigh = false) {
    HostScene host;
    host.camera = {{2, 2, 1}, {2, 2, 5}, {0, 1, 0}, 10.f};
    host.materials.push_back({.name = "terminal black", .kind = MaterialKind::Matte, .color = {0, 0, 0}});
    host.meshes.push_back(make_quad_mesh({0, 0, 5}, {7, 0, 5}, {7, 7, 5}, {0, 7, 5}));
    host.instances.push_back({.name = "terminal", .mesh_index = 0, .material_index = 0});
    // Primary rays miss the area light. Its contribution must pass through
    // actual volume NEE or the guided continuation and its angular MIS PDF.
    host.meshes.push_back(make_quad_mesh({2.5f, 1, 2}, {2.5f, 3, 2}, {2.5f, 3, 4}, {2.5f, 1, 4}));
    host.emitters.push_back({"side area", {4, 2, 1}, true});
    host.instances.push_back({.name = "side area", .mesh_index = 1, .material_index = 0, .emitter_index = 0u});

    nanovdb::tools::build::FloatGrid source(0.f);
    auto accessor = source.getAccessor();
    for (int x = 0; x != 8; ++x)
        for (int y = 0; y != 8; ++y)
            for (int z = 0; z != 8; ++z) accessor.setValue({x, y, z}, .2f + .1f * z);
    const auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto density = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    const auto attribute = field_grid({density, {}});
    auto phase = std::make_shared<MediumPhase>();
    phase->kind = PhaseKind::DualHg;
    phase->g1 = field_scalar_ramp(attribute, {{0.f, .1f}, {.9f, .65f}});
    phase->g2 = field_constant(-.45f);
    phase->weight = field_scalar_ramp(attribute, {{0.f, .25f}, {.9f, .7f}});
    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {.25f, .5f, .6f};
    material->albedo = field_color_ramp(attribute, {{0.f, {.45f, .6f, .8f}}, {.9f, {.8f, .65f, .45f}}});
    material->phase = std::move(phase);
    Medium medium;
    medium.name = "heterogeneous spatial material";
    medium.kind = MediumKind::Grid;
    medium.grid = std::move(density);
    medium.material = std::move(material);
    host.media.push_back(std::move(medium));
    host.volumes.push_back({.name = "heterogeneous fog", .medium_index = 0});
    host.media.push_back({.name = "overlapping legacy HG",
                          .kind = MediumKind::Homogeneous,
                          .sigma_a = {.025f, .02f, .01f},
                          .sigma_s = {.035f, .06f, .09f},
                          .g = -.25f});
    host.volumes.push_back(
        {.name = "overlapping fog", .medium_index = 1, .bounds = {{.5f, .5f, .5f}, {6.5f, 6.5f, 6.5f}}});
    if (rayleigh) {
        auto closure = std::make_shared<MediumPhase>();
        closure->kind = PhaseKind::Rayleigh;
        auto extra = std::make_shared<MediumMaterial>();
        extra->extinction = {.06f, .04f, .09f};
        extra->albedo = field_constant(Vec3{.45f, .8f, .6f});
        extra->phase = std::move(closure);
        Medium third;
        third.name = "overlapping Rayleigh";
        third.kind = MediumKind::Homogeneous;
        third.material = std::move(extra);
        host.media.push_back(std::move(third));
        host.volumes.push_back(
            {.name = "Rayleigh fog", .medium_index = 2, .bounds = {{.5f, .5f, .5f}, {6.5f, 6.5f, 6.5f}}});
    }
    return host;
}

// Synchronizing the submission before each poll makes the production URM
// state machine observable without a test-only capacity or estimator hook.
// Candidate -> commit needs two stages; three or more proves scratch growth
// caused at least one discarded and replayed candidate attempt.
unsigned complete_urm(runes::Device &device, MegaPathIntegrator &integrator, unsigned count, const std::string &label) {
    HostStage replay(label + "/complete-urm");
    const auto first = integrator.completed_spp();
    const auto previous = [&] {
        HostStage stage(label + "/read-prior-statistics");
        const auto result = integrator.volume_statistics();
        stage.finish();
        return result;
    }();
    auto stream = require(device.default_stream());
    {
        HostStage stage(label + "/submit-candidate");
        integrator.submit_batch(count);
        stage.finish();
    }
    for (unsigned stages = 1; stages <= 12; ++stages) {
        const auto stage_label = label + "/urm-stage-" + std::to_string(stages);
        {
            HostStage stage(stage_label + "/stream-synchronize");
            require(stream.synchronize());
            stage.finish();
        }
        if (stages == 1) {
            HostStage stage(stage_label + "/read-candidate-statistics");
            check(same_statistics(previous, integrator.volume_statistics()), label + " candidate published counters");
            stage.finish();
        }
        auto rejects_pending = [&](auto read) {
            bool rejected = false;
            try {
                read();
            } catch (const std::logic_error &) {
                rejected = true;
            }
            check(rejected, label + " exposed a pending candidate or commit");
        };
        rejects_pending([&] { (void)integrator.film(); });
        rejects_pending([&] { (void)integrator.gpu_film(); });
        for (const auto aov : aovs) rejects_pending([&] { (void)integrator.aov(aov); });
        const auto result = [&] {
            HostStage stage(stage_label + "/poll-batch");
            const auto batch = integrator.poll_batch();
            stage.finish();
            return batch;
        }();
        if (result) {
            check(stages >= 2 && result->first_sample == first && result->sample_count == count &&
                      result->completed_spp == first + count,
                  label + " published the wrong sample interval");
            batch_progress(*result, label);
            std::cout << "host replay=" << label << " synchronized_stages=" << stages << std::endl;
            replay.finish();
            return stages;
        }
        check(integrator.completed_spp() == first, label + " published incomplete samples");
        std::cout << "host replay=" << stage_label << " result=pending completed_spp=" << integrator.completed_spp()
                  << std::endl;
    }
    throw std::runtime_error(label + " did not finish within twelve replay/publication stages");
}

void exercise(runes::Device &device, const HostScene &host, const GpuScene &geometry, VolumeSamplingKind continuation,
              VolumeDirectSamplingKind direct, TransmittanceKind transmittance, bool rayleigh = false) {
    const std::string label = (rayleigh ? "rayleigh/" : "") + std::string{volume_sampling_name(continuation)} + "/" +
                              std::string{volume_direct_sampling_name(direct)} + "/" +
                              std::string{transmittance_name(transmittance)};
    HostStage configuration(label + "/configuration");
    RenderSettings settings{.seed = 90319,
                            .depth = 2,
                            .aovs = aov_mask,
                            .transmittance = transmittance,
                            .volume_sampling = continuation,
                            .volume_statistics = true};
    settings.volume_direct_sampling = direct;
    settings.volume_direction_guide = VolumeDirectionGuideKind::LightingCache;
    settings.functional.guide = FunctionalGuideKind::Estimator;
    settings.functional.quadrature_samples = 2;
    const auto resources = [&] {
        HostStage stage(label + "/prepare-render-resources");
        const auto result =
            prepare_render_resources(device, host, settings, preparation_progress(label + "/resources"));
        stage.finish();
        return result;
    }();
    check(resources.volumes.runtime && resources.volumes.runtime->region_count == (rayleigh ? 3u : 2u) &&
              resources.volumes.runtime->heterogeneous,
          label + " must use actual compact heterogeneous resources");
    check(resources.volume_direction_guide.enabled && resources.volume_direction_guide.angular_enabled &&
              !resources.volume_direction_guide.table.empty() && resources.volume_direction_guide.upload_bytes > 0,
          label + " did not enable the production lighting cache");
    check(resources.volume_direct_sampling == direct, label + " changed the explicit direct strategy");

    std::cout << label << " lighting-cache replay started" << std::endl;
    auto whole = construct_integrator(device, geometry, resources, settings, label + "/whole");
    unsigned stages = 1;
    if (transmittance == TransmittanceKind::UnbiasedRayMarching) {
        stages = complete_urm(device, whole, samples, label + " whole");
        check(stages >= 3, label + " fixture did not actually exercise scratch growth and candidate replay");
    } else {
        const auto batch = render_batch(device, whole, samples, label + "/whole");
        check(batch.first_sample == 0 && batch.sample_count == samples && batch.completed_spp == samples,
              label + " whole batch sample interval");
    }
    auto split = construct_integrator(device, geometry, resources, settings, label + "/split");
    if (transmittance == TransmittanceKind::UnbiasedRayMarching) {
        (void)complete_urm(device, split, 11, label + " first split");
        (void)complete_urm(device, split, samples - 11, label + " second split");
    } else {
        (void)render_batch(device, split, 11, label + "/first-split", {4, 4, 1});
        const auto second = render_batch(device, split, samples - 11, label + "/second-split", {8, 8, 1});
        check(second.first_sample == 11 && second.completed_spp == samples, label + " split reset sample indices");
    }
    HostStage readback(label + "/compare-whole-split-film-aovs-statistics");
    sowilo::test::snapshot_film(label + "-beauty", whole.film());
    for (const auto aov : aovs)
        sowilo::test::snapshot_film(label + "-" + std::string{aov_names[static_cast<unsigned>(aov)]}, whole.aov(aov));
    same_film(whole.film(), split.film(), label + " whole/split beauty");
    same_film(whole.film(), whole.gpu_film().download(), label + " GPU Film download");
    for (const auto aov : aovs)
        same_film(whole.aov(aov), split.aov(aov),
                  label + " whole/split AOV " + std::string{aov_names[static_cast<unsigned>(aov)]});
    check(positive_image(whole.film()), label + " must produce volume lighting");
    check(positive_image(whole.aov(Aov::Ng)), label + " must reach the visible terminal geometry for AOVs");
    const auto statistics = whole.volume_statistics();
    check(statistics.coefficient_queries > 0 && statistics.intervals > 0 && statistics.direct_connections > 0 &&
              same_statistics(statistics, split.volume_statistics()),
          label + " whole/split committed statistics differ or volume transport was not exercised");
    check((direct == VolumeDirectSamplingKind::Collision && statistics.direct_attempts == 0) ||
              (direct == VolumeDirectSamplingKind::DistanceEquiangularMis && statistics.direct_attempts > 0),
          label + " did not exercise the requested direct strategy");
    readback.finish();

    // Disable both optional consumers: their presence must not affect the
    // random streams, any replay decision, or the accumulated beauty values.
    auto plain_settings = settings;
    plain_settings.aovs = 0;
    plain_settings.volume_statistics = false;
    auto plain = construct_integrator(device, geometry, resources, plain_settings, label + "/plain");
    if (transmittance == TransmittanceKind::UnbiasedRayMarching)
        check(complete_urm(device, plain, samples, label + "/plain") == stages,
              label + " statistics/AOV switches changed URM replay decisions");
    else
        (void)render_batch(device, plain, samples, label + "/plain");
    HostStage plain_readback(label + "/compare-plain-film-status");
    same_film(whole.film(), plain.film(), label + " statistics/AOV switches changed beauty");
    check(same_statistics(plain.volume_statistics(), VolumeStatistics{}), label + " disabled counters were published");
    check(whole.numerical_failure_pixels() == 0 && split.numerical_failure_pixels() == 0 &&
              plain.numerical_failure_pixels() == 0,
          label + " numerical failure");
    plain_readback.finish();

    if (transmittance == TransmittanceKind::UnbiasedRayMarching) {
        // Isolate the statistics switch while keeping all four AOV kernels
        // active, including candidate scratch replay and Film compensation.
        auto uninstrumented_settings = settings;
        uninstrumented_settings.volume_statistics = false;
        auto uninstrumented =
            construct_integrator(device, geometry, resources, uninstrumented_settings, label + "/uninstrumented-aovs");
        check(complete_urm(device, uninstrumented, samples, label + "/uninstrumented-aovs") == stages,
              label + " statistics switch changed URM replay decisions");
        HostStage aov_readback(label + "/compare-uninstrumented-aovs-status");
        same_film(whole.film(), uninstrumented.film(), label + " statistics switch changed URM beauty");
        for (const auto aov : aovs)
            same_film(whole.aov(aov), uninstrumented.aov(aov),
                      label + " statistics switch changed URM AOV " +
                          std::string{aov_names[static_cast<unsigned>(aov)]});
        check(same_statistics(uninstrumented.volume_statistics(), VolumeStatistics{}) &&
                  uninstrumented.numerical_failure_pixels() == 0,
              label + " disabled URM statistics or numerical status");
        aov_readback.finish();
    }
    std::cout << label << " lighting-cache passed: " << width << 'x' << height << ", " << samples
              << " spp, whole URM stages=" << stages
              << ", cache bytes=" << resources.volume_direction_guide.upload_bytes
              << ", coefficient queries=" << statistics.coefficient_queries << ", intervals=" << statistics.intervals
              << ", direct connections=" << statistics.direct_connections << std::endl;
    configuration.finish();
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "vulkan";
        check(backend == "vulkan" || backend == "metal" || backend == "cpu",
              "guiding replay requires a native backend");
        const std::string_view requested = argc > 2 ? argv[2] : "all";
        auto configuration = requested;
        const bool rayleigh = configuration.starts_with("rayleigh-");
        if (rayleigh) configuration.remove_prefix(std::string_view{"rayleigh-"}.size());
        check(
            argc <= 3 && (configuration == "all" || configuration == "collision-rrt" || configuration == "mis-rrt" ||
                          configuration == "functional-urm" || (rayleigh && configuration == "functional-rrt")),
            "configuration must be all, collision-rrt, mis-rrt, functional-urm or rayleigh-{collision-rrt,functional-rrt,mis-rrt,functional-urm}");
        std::cout << "host requested_configuration=" << requested << " resolution=" << width << 'x' << height
                  << " spp=" << samples << " seed=90319 depth=2" << std::endl;
        auto device = [&] {
            HostStage stage("device-create");
            auto result = sowilo::test::device(backend);
            stage.finish();
            return result;
        }();
        const auto host = [&] {
            HostStage stage("fixture-create");
            const auto result = fixture(rayleigh);
            stage.finish();
            return result;
        }();
        const auto geometry = [&] {
            HostStage stage("geometry-upload");
            const auto result = upload_scene(device, host);
            stage.finish();
            return result;
        }();
        const auto start = std::chrono::steady_clock::now();
        if (configuration == "all" || configuration == "collision-rrt")
            exercise(device, host, geometry, VolumeSamplingKind::Collision, VolumeDirectSamplingKind::Collision,
                     TransmittanceKind::ResidualRatio, rayleigh);
        if (configuration == "all" || configuration == "mis-rrt")
            exercise(device, host, geometry, VolumeSamplingKind::Collision,
                     VolumeDirectSamplingKind::DistanceEquiangularMis, TransmittanceKind::ResidualRatio, rayleigh);
        if (rayleigh && (configuration == "all" || configuration == "functional-rrt"))
            exercise(device, host, geometry, VolumeSamplingKind::Functional, VolumeDirectSamplingKind::Collision,
                     TransmittanceKind::ResidualRatio, true);
        if (configuration == "all" || configuration == "functional-urm")
            exercise(device, host, geometry, VolumeSamplingKind::Functional, VolumeDirectSamplingKind::Collision,
                     TransmittanceKind::UnbiasedRayMarching, rayleigh);
        std::cout << "production lighting-cache batching, AOV, statistics and selected replay configuration "
                  << configuration << " passed in "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "volume guiding replay tests: " << error.what() << '\n';
        return 1;
    }
}
