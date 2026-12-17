#include "core/shader.hpp"
#include "integrator/path_tracing.hpp"
#include "camera/perspective.hpp"
#include "film/response_sampling.hpp"
#include "integrator/medium_boundary.hpp"
#include <utility>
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
    return roulette_survival_for_weight(absolute_max(throughput * eta_scale));
}
Float roulette_survival(Float throughput, Float eta_scale) {
    return roulette_survival_for_weight(abs(throughput * eta_scale));
}

PixelAccumulator::PixelAccumulator(const PathView &args, const PathOutputBuffers &outputs, UInt pixel)
    : args_{args}, outputs_{outputs}, pixel_{pixel}, sum_{args.sums.read(pixel), args.residuals.read(pixel)} {
    if constexpr (numerical_checks) numerical_status_.emplace(outputs.invalid_pixels->read(pixel));
    if (!outputs.counts.empty()) {
        auto &stats = statistics.emplace();
        const auto prior = outputs.counts->read(pixel);
        stats.query.extinction_queries = prior.x;
        stats.query.emission_queries = prior.y;
        stats.query.intervals = prior.z;
        if (!outputs.direct_counts.empty()) {
            const auto direct = outputs.direct_counts->read(pixel);
            stats.events.direct_tracking_events = direct.x;
            stats.connections.direct_connections = direct.y;
        }
        if (!outputs.spatial_counts.empty()) {
            const auto spatial = outputs.spatial_counts->read(pixel);
            stats.query.cell_fallbacks.emplace(spatial.x);
            stats.query.candidate_events.emplace(spatial.y);
        }
    }
    for (unsigned i = 0; i < diagnostics_.size(); ++i)
        if (!outputs.aovs[i].empty())
            diagnostics_[i].emplace(outputs.aovs[i]->read(pixel), outputs.aov_residuals[i]->read(pixel));
}

void PixelAccumulator::add_aov(unsigned index, Float3 color, Var<std::uint32_t> &invalid) {
    const auto valid = diagnostics_[index].value().add(color);
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !valid);
}

void PixelAccumulator::accumulate(Float3 value, Float weight, const std::optional<ShadowDiagnostic> &debug,
                                  Var<std::uint32_t> &invalid) {
    const auto valid = sum_.add(value * weight);
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !valid);
    if (debug) add_aov(0, debug->color * weight, invalid);
    if constexpr (numerical_checks) *numerical_status_ |= invalid;
}

void PixelAccumulator::commit() const {
    args_.sums.write(pixel_, sum_.sum);
    args_.residuals.write(pixel_, sum_.residual);
    if constexpr (numerical_checks) outputs_.invalid_pixels->write(pixel_, *numerical_status_);
    if (statistics) {
        const auto &queries = statistics->query;
        outputs_.counts->write(pixel_,
                               make_uint3(queries.extinction_queries, queries.emission_queries, queries.intervals));
        if (!outputs_.direct_counts.empty())
            outputs_.direct_counts->write(pixel_, make_uint2(statistics->events.direct_tracking_events,
                                                             statistics->connections.direct_connections));
        if (!outputs_.spatial_counts.empty())
            outputs_.spatial_counts->write(pixel_, make_uint2(*queries.cell_fallbacks, *queries.candidate_events));
    }
    for (unsigned i = 0; i < diagnostics_.size(); ++i)
        if (diagnostics_[i]) {
            outputs_.aovs[i]->write(pixel_, diagnostics_[i]->sum);
            outputs_.aov_residuals[i]->write(pixel_, diagnostics_[i]->residual);
        }
}

namespace {
// The clipped segment changes medium membership only. Even an opaque
// surface before the near plane must not block the search for later boundaries.
UInt medium_at_near_plane(const GeometryResources &scene, Float3 origin, Float3 direction, Float distance,
                          UInt camera_medium, const Float *shutter) {
    if (!scene.has_medium_interfaces) return camera_medium;
    Var medium = camera_medium;
    Var start = 0.f;
    $while (start < distance) {
        const auto hit = trace_scene(scene, Ray{origin, direction, start, distance}, shutter);
        // A hit on the near plane belongs to the visible primary ray.
        $if (any(!hit.hit, hit.t >= distance)) {
            $break;
        };
        $if ((scene.instance_media->read(hit.instance_index).w & 1u) != 0u) {
            medium = medium_on_side(scene, hit, boundary_normal(scene, hit, shutter), direction, medium);
        };
        start = max(next_float_up(hit.t), 0x1p-126f);
    };
    return medium;
}

template <class Color>
SampleContext begin_sample(const PathContext &context, const PathView &args, PixelAccumulator &film, UInt pixel,
                           UInt sample_index) {
    const auto &env = context.environment;
    const auto &resources = env.resources;
    const auto &camera = resources.camera_settings;
    auto sampler = resources.sampler.create(pixel, sample_index);
    sampler.observe(context.sample_observer);
    sampler.event("shutter");
    Var time = args.shutter.x;
    if (camera.shutter_close > camera.shutter_open) time += sampler.next_1d() * args.shutter.y;
    std::optional<Float> motion_time;
    if (!env.scene.moving.empty()) motion_time.emplace(time);
    sampler.event("jitter");
    const auto jitter = sampler.next_2d();
    const auto filter_x = sample_filter(resources.filter, jitter.x),
               filter_y = sample_filter(resources.filter, jitter.y);
    const auto filter_weight = filter_x.weight * filter_y.weight;
    Var lens = runes::float2{.5f, .5f};
    sampler.event("lens");
    if (resources.thin_lens) lens = sampler.next_2d();
    std::optional<SpectralContext> wavelength;
    if constexpr (std::is_same_v<Color, float>) {
        sampler.event("wavelength");
        wavelength.emplace(resources.spectral, sample_wavelength(sampler.next_1d()));
    }
    const auto id = dispatch_id(), size = dispatch_size();
    const bool tiled = env.manifold.replay();
    const UInt w = tiled ? UInt{args.tile.x} : UInt{size.x};
    const UInt h = tiled ? UInt{args.tile.y} : UInt{size.y};
    const UInt x = tiled ? pixel % w : UInt{id.x};
    const UInt y = tiled ? pixel / w : UInt{id.y};
    const auto primary = camera_ray(camera.kind, args.camera, x, y, w, h, filter_x.offset, filter_y.offset,
                                    resources.thin_lens, lens.x, lens.y);
    const Float3 origin = is_zero(camera.velocity) ? primary.ray.origin : primary.ray.origin + args.velocity * time;
    const auto segment = camera.clipping_range ? clip_camera_ray(primary.ray, camera.kind, args.camera) : primary.ray;
    const Float3 clipped_origin = camera.clipping_range ? origin + primary.ray.direction * segment.t_min : origin;
    const auto initial_medium =
        camera.clipping_range ? medium_at_near_plane(env.scene, origin, primary.ray.direction, segment.t_min,
                                                     resources.camera_medium, motion_time ? &*motion_time : nullptr)
                              : UInt{resources.camera_medium};
    const Float cone_width =
        camera.clipping_range ? primary.cone_width + segment.t_min * primary.cone_spread : primary.cone_width;
    std::optional<Float> clip_length;
    if (camera.clipping_range) clip_length.emplace(segment.t_max - segment.t_min);
    return {.film = film,
            .sampler = std::move(sampler),
            .motion_time = std::move(motion_time),
            .spectrum = std::move(wavelength),
            .filter_weight = filter_weight,
            .clipped_origin = clipped_origin,
            .primary_direction = primary.ray.direction,
            .initial_medium = initial_medium,
            .cone_width = cone_width,
            .cone_spread = primary.cone_spread,
            .clip_length = std::move(clip_length)};
}

template <class Color>
void add_environment(const PathEnvironment &env, const SampleContext &sample, PathState<Color> &path) {
    const auto &lights = env.resources.lights;
    if (!lights.environment.enabled && !lights.camera_environment.enabled) return;
    Var weight = 1.f;
    $if (has_measure(path.previous_pdf, PdfMeasure::SolidAngle)) {
        const auto competing =
            environment_light_pdf(lights, env.resources.light_sampler, path.previous_position, path.direction);
        weight = power_heuristic(path.previous_pdf, competing);
    };
    const auto emitted = environment_radiance(lights, path.direction, path.bounce == 0u, sample.spectral());
    path.radiance += path.throughput * path_color<Color>(emitted) * weight;
}

template <class Color> void trace_paths_mode(const PathContext &context, const PathView &args, UInt2 batch) {
    const auto &env = context.environment;
    const auto &materials = env.resources.materials;
    const auto &response = env.resources.film;
    const auto id = dispatch_id();
    const auto &work = env.manifold;
    Var lane = id.y * dispatch_size().x + id.x;
    Var pixel = clone(lane);
    if (work.replay()) {
        $if(args.tile.w != 0u) {
            Var index = id.x + 0u;
            $if((args.tile.w & 4u) != 0u) { index = id.x / (args.tile.w >> 3u); };
            lane = work.queue->read(((args.tile.w & 3u) - 1u) * manifold::capacity + index);
        };
        pixel = args.tile.z + lane;
    }
    PixelAccumulator film{args, context.outputs, pixel};
    std::optional<Var<bool>> incomplete;
    if (work.replay()) incomplete.emplace(false);
    $for(offset, batch.y) {
        auto sample = begin_sample<Color>(context, args, film, pixel, batch.x + offset);
        if (env.settings.mnee) {
            auto &state = sample.progress.emplace();
            const auto seed = env.settings.seed;
            state.key = sampling::sample_seed<UInt>(
                unsigned(seed) ^ sampling::pcg_hash(unsigned(seed >> 32)) ^ 0xf7d2a93bu, pixel, batch.x + offset);
            if (work.replay()) $if(args.tile.w != 0u) {
                    const auto saved = work.checkpoint->read(lane);
                    state.worker = (args.tile.w & 4u) != 0u;
                    state.stride = args.tile.w >> 3u;
                    state.slot = id.x;
                    state.resume = saved.x;
                    state.low = saved.y;
                    state.high = saved.z;
                    state.prefix = work.prefix->read(lane);
                };
        }
        PathState<Color> path{env, sample};
        // Depth counts real surface and volume scattering events. The terminal
        // ray still evaluates emission or environment, completing both MIS strategies.
        $while (path.bounce <= env.settings.depth) {
            const auto random =
                path_sampling::sample_bounce(sample.sampler, has_feature(materials.features, MaterialFeature::Cutouts));
            Var ray_limit = ray_max;
            // Interface-only crossings retain the primary far plane.
            if (sample.clip_length)
                $if (path.bounce == 0u) {
                    const auto forward = args.camera.read(1u).xyz();
                    const auto traveled =
                        dot(path.origin - sample.clipped_origin, forward) / dot(sample.primary_direction, forward);
                    ray_limit = max(0.f, *sample.clip_length - traveled);
                };
            const auto camera_ray = path.bounce == 0u;
            const auto hit =
                trace_accepted(env.scene, materials, Ray{path.origin, path.direction, 0.f, ray_limit}, path.cone_width,
                               path.cone_spread, random.cutout_raw, sample.shutter(), &camera_ray);
            Var volume_shadow_seed = 0u;
            record_region("path.volume",
                          [&] { record_volume(env, sample, path, hit, ray_limit, random, volume_shadow_seed); });
            if (!env.settings.volume_multiple_scattering)
                $if (path.bounce > env.settings.depth) {
                    $break;
                };
            $if (!hit.hit) {
                add_environment(env, sample, path);
                $break;
            };
            record_region("path.surface", [&] { record_surface(env, sample, path, hit, random, volume_shadow_seed); });
            path.bounce += 1u;
        };
        if (sample.progress) {
            auto &state = *sample.progress;
            if (work.replay()) {
                $if(state.worker) {
                    *incomplete = true;
                    $break;
                };
                $if(state.pending) {
                    *incomplete = true;
                    work.checkpoint->write(lane, make_uint4(state.resume, state.low, state.high, 0u));
                    work.prefix->write(lane, state.prefix);
                    const auto slot = work.size->atomic_fetch_add(0u, 1u);
                    work.queue->write((args.tile.w & 1u) * manifold::capacity + slot, lane);
                    $break;
                };
            }
            path.radiance += path_color<Color>(state.prefix);
        }
        // Termination preserves all contributions accumulated before the break.
        const auto value = [&] {
            if constexpr (std::is_same_v<Color, float>)
                return spectral_film_response(response, sample.spectrum->resources, sample.spectrum->wavelength,
                                              path.radiance);
            else
                return film_response(response, path.radiance);
        }();
        film.accumulate(value, sample.filter_weight, path.debug, path.invalid);
    };
    if (incomplete) {
        $if(!*incomplete) { film.commit(); };
    } else
        film.commit();
}
} // namespace

void trace_paths(const PathContext &context, PathView args, UInt2 batch) {
    const bool has_spectral_resources = !context.environment.resources.spectral.observer.empty();
    if (context.environment.settings.color_mode == ColorMode::Spectral) {
        if (!has_spectral_resources) throw std::invalid_argument("spectral rendering requires spectral resources");
        trace_paths_mode<float>(context, args, batch);
    } else {
        if (context.environment.settings.color_mode != ColorMode::Rgb || has_spectral_resources)
            throw std::invalid_argument("path color mode does not match prepared resources");
        trace_paths_mode<runes::float3>(context, args, batch);
    }
}

} // namespace sowilo::path_tracing
