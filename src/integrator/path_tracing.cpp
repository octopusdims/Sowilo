#include "integrator/path_tracing.hpp"
#include "camera/perspective.hpp"
#include "film/response_sampling.hpp"
#include "integrator/visibility.hpp"
#include <algorithm>

namespace sowilo::path_tracing {

Float roulette_survival(V3 throughput, F eta_scale) {
    const auto weight = volume::absolute_max_component(scale(throughput, eta_scale));
    Var<float> survival = 1.f;
    if_(weight < roulette_full_survival_threshold, [&] { survival.store(max(weight, roulette_min_survival)); });
    return survival.load();
}

void trace_paths(const PathContext &context, BufferRead<runes::float3> prior_sums, BufferReadWrite<runes::float3> sums,
                 Uniform<runes::uint4> batch, BufferReadWrite<runes::float3> samples_scratch,
                 BufferReadWrite<runes::float3> means_scratch, BufferReadWrite<std::uint32_t> required,
                 BufferReadWrite<runes::uint4> sms_jobs, BufferReadWrite<std::uint32_t> sms_pending,
                 BufferReadWrite<std::uint32_t> sms_progress) {
    const auto &camera = context.resources.camera;
    const auto &camera_settings = context.resources.camera_settings;
    const auto &camera_medium = context.resources.camera_medium;
    const auto &thin_lens = context.resources.thin_lens;
    const auto &filter = context.resources.filter;
    const auto &materials = context.resources.materials;
    const auto &lights = context.resources.lights;
    const auto &light_sampler = context.resources.light_sampler;
    const auto &boundaries = context.resources.boundaries;
    const auto &response = context.resources.film;
    const auto &prepared_sampler = context.resources.sampler;
    const auto &direction_guide = context.resources.volume_direction_guide;
    const volume::GuidedFluence fluence(context.resources.volume_fluence, direction_guide,
                                        context.settings.volume_direction_guide ==
                                            VolumeDirectionGuideKind::LightingCache);
    const auto &max_depth = context.settings.depth;
    const auto &mask = context.settings.aovs;
    const auto &estimator = context.settings.transmittance;
    const auto effective_direct = context.settings.volume_direct_sampling == VolumeDirectSamplingKind::Auto
                                      ? context.resources.volume_direct_sampling
                                      : context.settings.volume_direct_sampling;
    const bool direct_mis = effective_direct == VolumeDirectSamplingKind::DistanceEquiangularMis;
    const auto &ray_steps = context.settings.ray_marching_steps;
    const auto &series_order = context.settings.series_order;
    const auto &scene_template = context.scene_template;
    const auto &width = context.width;
    const auto &height = context.height;
    const auto &aovs = context.aovs;
    const auto &prior_aovs = context.prior_aovs;
    const auto &counts = context.counts;
    const auto &prior_counts = context.prior_counts;
    const auto &direct_counts = context.direct_counts;
    const auto &invalid_pixels = context.invalid_pixels;
    const auto &prior_invalid = context.prior_invalid;

    const auto bounds = batch.value();
    const auto first_sample = extract<0>(bounds), sample_count = extract<1>(bounds), capacity = extract<2>(bounds);
    const auto first_row = extract<3>(bounds) >> 1u;
    const bool sms_cache = estimator != TransmittanceKind::UnbiasedRayMarching && !context.settings.volume_statistics;
    const bool sample_continuation = context.settings.mnee && context.settings.manifold_method == ManifoldMethod::Sms &&
                                     context.resources.manifold_seeds.mapped;
    Var<std::uint32_t> queue_pixels = width * height, queue_pixel = 0u;
    const auto coordinates = [&] {
        if (sample_continuation) {
            const auto pixels_per_sample = std::uint32_t(
                context.sms_queue_budget_bytes / (sms::job_rows * sizeof(runes::uint4)) / std::max(1u, max_depth));
            Var<std::uint32_t> tile = UInt{pixels_per_sample} / sample_count;
            if_(tile.load() == 0u, [&] { tile.store(1u); });
            if_(tile.load() > std::min(sms::mapped_tile_capacity, width * height),
                [&] { tile.store(std::min(sms::mapped_tile_capacity, width * height)); });
            const auto first_pixel = first_row * tile.load();
            const auto remaining = width * height - first_pixel;
            if_(tile.load() > remaining, [&] { tile.store(remaining); });
            const auto local = dispatch_id().y * sms::mapped_tile_side + dispatch_id().x;
            if_(local >= tile.load(), [&] { return_(); });
            queue_pixel.store(local);
            queue_pixels.store(tile.load());
            const auto global = first_pixel + local;
            return make_uint2(global % width, global / width);
        }
        return make_uint2(dispatch_id().x, dispatch_id().y + first_row);
    }();
    const auto x = extract<0>(coordinates), y = extract<1>(coordinates), pixel = y * width + x;
    if (!context.execution_counts.empty())
        for_(ExecutionCounters::count,
             [&](UInt i) { context.execution_counts->write(pixel * ExecutionCounters::count + i, 0u); });
    if (!sample_continuation) queue_pixel.store(pixel);
    const auto replay = (extract<3>(bounds) & 1u) != 0u;
    Var<std::uint32_t> first_offset = 0u;
    if (context.settings.mnee && context.settings.manifold_method == ManifoldMethod::Sms) {
        if (!sample_continuation) {
            const auto rows_per_sample =
                std::uint32_t(context.sms_queue_budget_bytes / (sms::job_rows * sizeof(runes::uint4)) /
                              std::max(1u, max_depth) / width);
            Var<std::uint32_t> rows = UInt{rows_per_sample} / sample_count;
            if_(rows.load() == 0u, [&] { rows.store(1u); });
            if_(rows.load() > height - first_row, [&] { rows.store(height - first_row); });
            queue_pixels.store(rows.load() * width);
            queue_pixel.store(dispatch_id().y * width + x);
        }
        if (sms_cache)
            if_(((extract<3>(bounds) & 1u) != 0u) & (sms_pending.read(queue_pixel.load()) == 0u), [&] { return_(); });
        sms_pending.write(queue_pixel.load(), 0u);
        if (sample_continuation) {
            if_else(
                replay, [&] { first_offset.store(sms_progress.read(queue_pixel.load())); },
                [&] { sms_progress.write(queue_pixel.load(), 0u); });
            if_(first_offset.load() == sample_count, [&] { return_(); });
        }
    }
    if (estimator == TransmittanceKind::UnbiasedRayMarching) required.write(pixel, 0u);
    volume::UrmWorkspace workspace{samples_scratch, means_scratch, required, pixel, capacity};
    FilmSum sum{prior_sums.read(pixel), context.prior_residuals->read(pixel)};
    if (sample_continuation)
        if_(replay, [&] {
            sum.sum.store(sums.read(pixel));
            sum.residual.store(context.residuals->read(pixel));
        });
    Var<std::uint32_t> numerical_status = 0u;
    if constexpr (numerical_checks) numerical_status.store(prior_invalid->read(pixel));
    if constexpr (numerical_checks)
        if (sample_continuation) if_(replay, [&] { numerical_status.store(invalid_pixels->read(pixel)); });
    volume::TrackingStatistics statistics;
    auto *stats = counts.empty() ? nullptr : &statistics;
    const auto method = estimator == TransmittanceKind::UnbiasedRayMarching ? volume::TransmittanceMethod{workspace}
                                                                            : volume::TransmittanceMethod{estimator};
    const volume::TransmittanceOptions options{
        .statistics = stats, .ray_marching_steps = ray_steps, .series_order = series_order};
    if (stats) {
        const auto prior = prior_counts->read(pixel);
        stats->extinction_queries.store(extract<0>(prior));
        stats->emission_queries.store(extract<1>(prior));
        stats->intervals.store(extract<2>(prior));
        if (!context.prior_direct_counts.empty()) {
            const auto prior_direct = context.prior_direct_counts->read(pixel);
            stats->direct_attempts.store(extract<0>(prior_direct));
            stats->direct_tracking_events.store(extract<1>(prior_direct));
            stats->direct_connections.store(extract<2>(prior_direct));
        }
        if (sample_continuation)
            if_(replay, [&] {
                const auto saved = counts->read(pixel);
                stats->extinction_queries.store(extract<0>(saved));
                stats->emission_queries.store(extract<1>(saved));
                stats->intervals.store(extract<2>(saved));
                if (!direct_counts.empty()) {
                    const auto direct = direct_counts->read(pixel);
                    stats->direct_attempts.store(extract<0>(direct));
                    stats->direct_tracking_events.store(extract<1>(direct));
                    stats->direct_connections.store(extract<2>(direct));
                }
            });
    }
    std::array<FilmSum, 4> diagnostic_sums;
    for (unsigned i = 0; i < 4; ++i)
        if (mask & (1u << i)) {
            diagnostic_sums[i].sum.store(prior_aovs[i]->read(pixel));
            diagnostic_sums[i].residual.store(context.prior_aov_residuals[i]->read(pixel));
            if (sample_continuation)
                if_(replay, [&] {
                    diagnostic_sums[i].sum.store(aovs[i]->read(pixel));
                    diagnostic_sums[i].residual.store(context.aov_residuals[i]->read(pixel));
                });
        }
    auto store_candidate = [&] {
        sums.write(pixel, sum.sum.load());
        context.residuals->write(pixel, sum.residual.load());
        if constexpr (numerical_checks) invalid_pixels->write(pixel, numerical_status.load());
        if (stats)
            counts->write(pixel, make_uint3(stats->extinction_queries.load(), stats->emission_queries.load(),
                                            stats->intervals.load()));
        if (!direct_counts.empty())
            direct_counts->write(pixel, make_uint3(stats->direct_attempts.load(), stats->direct_tracking_events.load(),
                                                   stats->direct_connections.load()));
        for (unsigned i = 0; i < 4; ++i)
            if (mask & (1u << i)) {
                aovs[i]->write(pixel, diagnostic_sums[i].sum.load());
                context.aov_residuals[i]->write(pixel, diagnostic_sums[i].residual.load());
            }
    };
    if (sample_continuation) if_(!replay, store_candidate);
    const PathRecordRefs record{fluence, stats, method, options, direct_mis, diagnostic_sums};
    for_(first_offset.load(), sample_count, 1u, [&](UInt offset) {
        Var<std::uint32_t> invalid = 0u;
        auto sampler = prepared_sampler.create(UInt{pixel}, UInt{first_sample + offset});
        auto scene = scene_template;
        if (!context.execution_counts.empty())
            scene.execution_counters = std::make_shared<ExecutionCounters>(
                ExecutionCounters{context.execution_counts, UInt{pixel * ExecutionCounters::count}});
        Var<float> time = camera_settings.shutter_open;
        if (camera_settings.shutter_close > camera_settings.shutter_open)
            time.store(time.load() +
                       sampler.next_1d() * (camera_settings.shutter_close - camera_settings.shutter_open));
        if (!scene.moving.empty()) scene.time = std::make_shared<const Float>(time.load());
        const auto jitter = sampler.next_2d();
        const auto filter_x = sample_filter(filter, extract<0>(jitter)),
                   filter_y = sample_filter(filter, extract<1>(jitter));
        const auto jitter_x = filter_x.offset, jitter_y = filter_y.offset;
        const auto filter_weight = filter_x.weight * filter_y.weight;
        Var<runes::float2> lens = runes::float2{.5f, .5f};
        if (thin_lens) lens.store(sampler.next_2d());
        const auto primary = camera_ray(camera_settings.kind, camera, x, y, UInt{width}, UInt{height}, jitter_x,
                                        jitter_y, thin_lens, extract<0>(lens.load()), extract<1>(lens.load()));
        Var<runes::float3> origin = primary.ray.origin, direction = primary.ray.direction;
        const auto velocity = camera_settings.velocity;
        if (!is_zero(velocity)) origin.store(origin.load() + scale(Float3{to_runes(velocity)}, time.load()));
        Var<runes::float3> radiance = runes::float3{}, throughput = runes::float3{1, 1, 1};
        Var<runes::float3> volume_guide = runes::float3{1, 1, 1};
        Var<float> eta_scale = 1.f;
        Var<std::uint32_t> medium = camera_medium;
        Var<float> cone_width = primary.cone_width, cone_spread = primary.cone_spread;
        Var<runes::float3> previous_position = runes::float3{};
        Var<runes::float3> finite_selection_reference = runes::float3{};
        PdfState previous_pdf{solid_angle_pdf(Float{0.f})};
        // Angular MIS applies to the entire source integral until the next
        // real scattering event. Null interfaces preserve this weight.
        Var<float> emission_mis_weight = 1.f;
        manifold::PathState manifold_path;
        manifold_path.chain.rough =
            context.settings.manifold_method == ManifoldMethod::Sms && context.resources.manifold_seeds.rough;
        manifold_path.chain.mapped =
            context.settings.manifold_method == ManifoldMethod::Sms && context.resources.manifold_seeds.mapped;
        ShadowDiagnostic debug;
        debug.enabled = (mask & aov_bit(Aov::Shadow)) != 0 && scene.accel.valid();
        debug.boundaries = boundaries;
        // max_depth counts real surface and volume scattering events. The additional terminal
        // ray still evaluates emission/environment, completing both MIS strategies.
        Var<std::uint32_t> bounce = 0u;
        const sms::Workspace sms_workspace{sms_jobs,
                                           sms_pending,
                                           (offset * queue_pixels.load() + queue_pixel.load()) * max_depth,
                                           UInt{pixel},
                                           queue_pixel.load(),
                                           UInt{first_sample + offset},
                                           context.settings.sms_trial_batch,
                                           context.settings.mnee &&
                                               context.settings.manifold_method == ManifoldMethod::Sms,
                                           sms_cache};
        const PathStateRefs state{scene,
                                  sampler,
                                  invalid,
                                  medium,
                                  bounce,
                                  origin,
                                  direction,
                                  radiance,
                                  throughput,
                                  volume_guide,
                                  previous_position,
                                  finite_selection_reference,
                                  eta_scale,
                                  cone_width,
                                  cone_spread,
                                  emission_mis_weight,
                                  previous_pdf,
                                  manifold_path,
                                  debug,
                                  filter_weight,
                                  pixel,
                                  first_sample,
                                  offset,
                                  sms_workspace};
        while_([&] { return bounce.load() <= max_depth; },
               [&] {
                   const auto random =
                       path_sampling::sample_bounce(sampler, has_feature(materials.features, SceneFeature::Cutouts));
                   const auto hit = trace_accepted(scene, materials,
                                                   Ray{origin.load(), direction.load(), Float{0.f}, Float{ray_max}},
                                                   cone_width.load(), cone_spread.load(), random.cutout_raw.load());
                   Var<std::uint32_t> volume_shadow_seed = 0u;
                   record_volume(context, record, state, hit, random, volume_shadow_seed);
                   if_(!hit.hit, [&] {
                       if (lights.count) {
                           Var<float> weight = 1.f;
                           if_(has_measure(previous_pdf.load(), PdfMeasure::SolidAngle), [&] {
                               const auto competing = environment_light_pdf(lights, light_sampler,
                                                                            previous_position.load(), direction.load());
                               weight.store(power_heuristic(previous_pdf.load(), competing));
                           });
                           if (context.mnee && lights.environment.enabled &&
                               context.settings.manifold_method == ManifoldMethod::Sms) {
                               const auto seed = sampler.next_raw();
                               if_(sms::owns(scene, materials, context.resources.manifold_seeds, manifold_path,
                                             manifold::Target{direction.load(), direction.load(), Bool{true}}, seed),
                                   [&] { weight.store(0.f); });
                           }
                           radiance.store(radiance.load() +
                                          scale(throughput.load() * environment_radiance(lights, direction.load()),
                                                weight.load()));
                       }
                       break_();
                   });
                   record_surface(context, record, state, hit, random, volume_shadow_seed);
                   bounce.store(bounce.load() + (1u));
               });
        // Path termination preserves prior contributions. Check once for
        // non-finite radiance, sensor response and accumulation overflow.
        if (sample_continuation) {
            if (estimator == TransmittanceKind::UnbiasedRayMarching)
                if_(required.read(pixel) != 0u,
                    [&] { sms_pending.write(queue_pixel.load(), sms_pending.read(queue_pixel.load()) | 1u); });
            // Keep the saved prefix untouched until the whole current sample,
            // including every deferred estimator and AOV, has completed.
            if_(sms_pending.read(queue_pixel.load()) != 0u, [&] { break_(); });
        }
        const auto valid = sum.add(scale(film_response(response, radiance.load()), filter_weight));
        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !valid);
        if (debug.enabled) {
            const auto aov_valid = diagnostic_sums[0].add(scale(debug.color.load(), filter_weight));
            SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !aov_valid);
        }
        if constexpr (numerical_checks) numerical_status.store(numerical_status.load() | invalid.load());
        if (sample_continuation) {
            // Save each complete prefix before starting another sample. A
            // subsequent SMS/URM wait must not publish its partial AOVs or
            // volume counters over this checkpoint.
            store_candidate();
            sms_progress.write(queue_pixel.load(), offset + 1u);
            if_(offset + 1u - first_offset.load() >= sms::mapped_samples_per_dispatch, [&] {
                if_(offset + 1u < sample_count, [&] { sms_pending.write(queue_pixel.load(), 1u); });
                break_();
            });
        }
    });
    if (!sample_continuation) store_candidate();
}

} // namespace sowilo::path_tracing
