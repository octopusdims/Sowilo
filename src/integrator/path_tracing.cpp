#include "core/shader.hpp"
#include "integrator/path_tracing.hpp"
#include "camera/perspective.hpp"
#include "film/response_sampling.hpp"
#include "integrator/visibility.hpp"
#include <algorithm>
#include <optional>

namespace sowilo::path_tracing {

namespace {
Float roulette_survival_for_weight(Float weight) {
    Var survival = 1.f;
    $if (weight < roulette_full_survival_threshold) {
        survival = max(weight, roulette_min_survival);
    };
    return survival;
}
} // namespace

Float roulette_survival(Float3 throughput, Float eta_scale) {
    return roulette_survival_for_weight(volume::absolute_max_component(throughput * eta_scale));
}
Float roulette_survival(Float throughput, Float eta_scale) {
    return roulette_survival_for_weight(absolute(throughput * eta_scale));
}

template <class Color> void trace_paths_mode(const PathContext &context, PathView args, UInt2 batch) {
    constexpr bool spectral_mode = std::is_same_v<Color, float>;
    const auto camera = args.camera;
    const auto sums = args.sums;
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
    const auto &max_depth = context.settings.depth;
    const auto &mask = context.settings.aovs;
    const auto &estimator = context.settings.transmittance;
    const auto &scene_template = context.scene_template;
    const auto width = dispatch_size().x, height = dispatch_size().y;
    const auto &aovs = context.aovs;
    const auto &counts = context.counts;
    const auto &direct_counts = context.direct_counts;
    const auto &spatial_counts = context.spatial_counts;
    const auto &invalid_pixels = context.invalid_pixels;

    const auto first_sample = batch.x, sample_count = batch.y;
    const auto x = dispatch_id().x, y = dispatch_id().y, pixel = y * width + x;
    FilmSum sum{sums.read(pixel), args.residuals.read(pixel)};

    Var numerical_status = 0u;
    if constexpr (numerical_checks) numerical_status = invalid_pixels->read(pixel);
    volume::VolumeRecords statistics;
    auto *queries = counts.empty() ? nullptr : &statistics.query;
    auto *events = counts.empty() ? nullptr : &statistics.events;
    auto *connections = counts.empty() ? nullptr : &statistics.connections;
    const volume::TransmittanceMethod method{estimator};
    const volume::TransmittanceOptions options{.statistics = queries};
    if (queries) {
        const auto prior = counts->read(pixel);
        queries->extinction_queries = prior.x;
        queries->emission_queries = prior.y;
        queries->intervals = prior.z;
        if (!context.direct_counts.empty()) {
            const auto prior_direct = context.direct_counts->read(pixel);
            events->direct_tracking_events = prior_direct.x;
            connections->direct_connections = prior_direct.y;
        }
        if (!spatial_counts.empty()) {
            const auto prior_spatial = spatial_counts->read(pixel);
            queries->cell_fallbacks.emplace(prior_spatial.x);
            queries->candidate_events.emplace(prior_spatial.y);
        }
    }
    std::array<FilmSum, 4> diagnostic_sums;
    for (unsigned i = 0; i < 4; ++i)
        if (mask & (1u << i)) {
            diagnostic_sums[i].sum = aovs[i]->read(pixel);
            diagnostic_sums[i].residual = context.aov_residuals[i]->read(pixel);
        }
    auto store_sample_sums = [&] {
        sums.write(pixel, sum.sum);
        args.residuals.write(pixel, sum.residual);
        if constexpr (numerical_checks) invalid_pixels->write(pixel, numerical_status);
        if (queries)
            counts->write(pixel,
                          make_uint3(queries->extinction_queries, queries->emission_queries, queries->intervals));
        if (!direct_counts.empty())
            direct_counts->write(pixel, make_uint2(events->direct_tracking_events, connections->direct_connections));
        if (!spatial_counts.empty())
            spatial_counts->write(pixel, make_uint2(*queries->cell_fallbacks, *queries->candidate_events));
        for (unsigned i = 0; i < 4; ++i)
            if (mask & (1u << i)) {
                aovs[i]->write(pixel, diagnostic_sums[i].sum);
                context.aov_residuals[i]->write(pixel, diagnostic_sums[i].residual);
            }
    };

    const PathRecordRefs record{queries, events, connections, method, options, diagnostic_sums};
    $for (offset, sample_count) {
        Var invalid = 0u;
        auto sampler = prepared_sampler.create(UInt{pixel}, UInt{first_sample + offset});
        sampler.observe(context.sample_observer);
        sampler.event("shutter");
        auto &scene = scene_template;
        Var time = args.shutter.x;
        if (camera_settings.shutter_close > camera_settings.shutter_open) time += sampler.next_1d() * args.shutter.y;
        std::optional<Float> shutter_value;
        const Float *shutter = nullptr;
        if (!scene.moving.empty()) {
            shutter_value.emplace(time);
            shutter = &*shutter_value;
        }
        sampler.event("jitter");
        const auto jitter = sampler.next_2d();
        const auto filter_x = sample_filter(filter, jitter.x), filter_y = sample_filter(filter, jitter.y);
        const auto jitter_x = filter_x.offset, jitter_y = filter_y.offset;
        const auto filter_weight = filter_x.weight * filter_y.weight;
        Var lens = runes::float2{.5f, .5f};
        sampler.event("lens");
        if (thin_lens) lens = sampler.next_2d();
        std::optional<SpectralContext> spectral;
        if constexpr (spectral_mode) {
            sampler.event("wavelength");
            spectral.emplace(context.resources.spectral, sample_wavelength(sampler.next_1d()));
        }
        const auto primary = camera_ray(camera_settings.kind, camera, x, y, UInt{width}, UInt{height}, jitter_x,
                                        jitter_y, thin_lens, lens.x, lens.y);
        Var origin = primary.ray.origin, direction = primary.ray.direction;
        const auto velocity = camera_settings.velocity;
        if (!is_zero(velocity)) origin += args.velocity * time;
        const auto primary_segment =
            camera_settings.clipping_range ? clip_camera_ray(primary.ray, camera_settings.kind, camera) : primary.ray;
        if (camera_settings.clipping_range) origin += primary.ray.direction * primary_segment.t_min;
        const auto clipped_origin = def(origin);
        constexpr auto unit_throughput = [] {
            if constexpr (std::is_same_v<Color, float>)
                return 1.f;
            else
                return runes::float3{1, 1, 1};
        }();
        Var radiance = Color{}, throughput = unit_throughput;
        Var eta_scale = 1.f;
        Var medium = camera_medium;
        Var cone_width = primary.cone_width, cone_spread = primary.cone_spread;
        if (camera_settings.clipping_range) cone_width += primary_segment.t_min * primary.cone_spread;
        Var previous_position = runes::float3{};
        Var previous_light_links = ~0u; // Camera visibility includes every light.
        Var finite_selection_reference = runes::float3{};
        PdfState previous_pdf{solid_angle_pdf(Float{0.f})};
        // Angular MIS applies to the entire source integral until the next
        // real scattering event. Null interfaces preserve this weight.
        Var emission_mis_weight = 1.f;
        ShadowDiagnostic debug;
        debug.enabled = (mask & aov_bit(Aov::Shadow)) != 0 && scene.accel.valid();
        debug.boundaries = boundaries;
        // max_depth counts real surface and volume scattering events. The additional terminal
        // ray still evaluates emission/environment, completing both MIS strategies.
        Var bounce = 0u;
        const BasicPathStateRefs<Color> state{scene,
                                              sampler,
                                              invalid,
                                              medium,
                                              bounce,
                                              origin,
                                              direction,
                                              radiance,
                                              throughput,
                                              previous_position,
                                              finite_selection_reference,
                                              eta_scale,
                                              cone_width,
                                              cone_spread,
                                              emission_mis_weight,
                                              previous_pdf,
                                              debug,
                                              filter_weight,
                                              shutter,
                                              spectral ? &*spectral : nullptr,
                                              previous_light_links};
        $while (bounce <= max_depth) {
            const auto random =
                path_sampling::sample_bounce(sampler, has_feature(materials.features, MaterialFeature::Cutouts));
            Var ray_limit = ray_max;
            // Interface-only crossings retain the primary far plane.
            if (camera_settings.clipping_range)
                $if (bounce == 0u) {
                    const auto forward = camera.read(1u).xyz();
                    const auto traveled = dot3(origin - clipped_origin, forward) / dot3(primary.ray.direction, forward);
                    ray_limit = maximum(0.f, primary_segment.t_max - primary_segment.t_min - traveled);
                };
            const auto camera_ray = bounce == 0u;
            const auto hit = trace_accepted(scene, materials, Ray{origin, direction, Float{0.f}, ray_limit}, cone_width,
                                            cone_spread, random.cutout_raw, shutter, &camera_ray);
            Var volume_shadow_seed = 0u;
            record_volume(context, record, state, hit, ray_limit, random, volume_shadow_seed);
            if (!context.settings.volume_multiple_scattering)
                $if (bounce > max_depth) {
                    $break;
                };
            $if (!hit.hit) {
                if (lights.environment.enabled || lights.camera_environment.enabled) {
                    Var weight = 1.f;
                    $if (has_measure(previous_pdf, PdfMeasure::SolidAngle)) {
                        const auto competing =
                            environment_light_pdf(lights, light_sampler, previous_position, direction);
                        weight = power_heuristic(previous_pdf, competing);
                    };

                    radiance +=
                        throughput *
                        path_color<Color>(environment_radiance(lights, direction, bounce == 0u, state.spectral)) *
                        weight;
                }
                $break;
            };
            record_surface(context, record, state, hit, random, volume_shadow_seed);
            bounce += 1u;
        };
        // Path termination preserves prior contributions. Check once for
        // non-finite radiance, sensor response and accumulation overflow.

        const auto film_value = [&] {
            if constexpr (spectral_mode)
                return spectral_film_response(response, spectral->resources, spectral->wavelength, radiance);
            else
                return film_response(response, radiance);
        }();
        const auto valid = sum.add(film_value * filter_weight);
        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !valid);
        if (debug.enabled) {
            const auto aov_valid = diagnostic_sums[0].add(debug.color * filter_weight);
            SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !aov_valid);
        }
        if constexpr (numerical_checks) numerical_status |= invalid;
    };
    store_sample_sums();
}

void trace_paths(const PathContext &context, PathView args, UInt2 batch) {
    const bool has_spectral_resources = !context.resources.spectral.observer.empty();
    if (context.settings.color_mode == ColorMode::Spectral) {
        if (!has_spectral_resources) throw std::invalid_argument("spectral rendering requires spectral resources");
        trace_paths_mode<float>(context, args, batch);
    } else {
        if (context.settings.color_mode != ColorMode::Rgb || has_spectral_resources)
            throw std::invalid_argument("path color mode does not match prepared resources");
        trace_paths_mode<runes::float3>(context, args, batch);
    }
}

} // namespace sowilo::path_tracing
