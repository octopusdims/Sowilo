#include "core/shader.hpp"
#include "integrator/path_tracing.hpp"
#include "integrator/direct_lighting.hpp"
#include "transport/phase_mixture.hpp"

namespace sowilo::path_tracing {

template <class Color>
void record_volume(const PathEnvironment &env, SampleContext &sample, PathState<Color> &path, const Hit &hit,
                   Float ray_limit, const path_sampling::BounceSamples &random,
                   Var<std::uint32_t> &volume_shadow_seed) {
    const auto &materials = env.resources.materials;
    const auto &volumes = env.resources.volumes;
    const auto &lights = env.resources.lights;
    const auto &light_sampler = env.resources.light_sampler;
    const auto &max_depth = env.settings.depth;
    const auto multiple_scattering = env.settings.volume_multiple_scattering;
    const auto mis_weight = [&](const dsl::Pdf &light, const dsl::Pdf &phase) {
        return power_heuristic(light, multiple_scattering ? phase : solid_angle_pdf(0.f));
    };
    const auto &scene = env.scene;
    const auto *shutter = sample.shutter();
    const auto *spectral = sample.spectral();
    auto &sampler = sample.sampler;
    const auto options = sample.film.tracking_options();
    const volume::TransmittanceMethod method{env.settings.transmittance};
    auto *queries = options.statistics;
    auto &stats = sample.film.statistics;
    auto *events = stats ? &stats->events : nullptr;

    if (!volumes.empty()) {
        sampler.event("volume");
        const auto volume_seed = sampler.next_raw();
        volume_shadow_seed = sampler.next_raw();
        Var distance = ray_limit;
        $if (hit.hit) {
            distance = hit.t;
        };
        Var segment_emission = Color{};
        volume::Collision collision;
        if (!volumes.scattering() && !volumes.emissive())
            path.throughput *=
                path_color<Color>(volume::transmittance(volumes, path.origin, path.direction, distance, volume_seed,
                                                        path.invalid, path.medium, method, options, spectral));
        else {
            const auto segment = volume::sample_collision_segment(
                volumes, path.origin, path.direction, distance, Float3{path.throughput}, volume_seed, path.invalid,
                path.medium, queries, events, env.settings.sampler == SamplerKind::Sobol, spectral);
            path.throughput = path_color<Color>(segment.continuation.throughput);
            collision = segment.continuation.collision;
            segment_emission = path_color<Color>(segment.source_radiance);
            if (!volumes.has_emitters()) path.radiance += segment_emission;
        }
        if (volumes.has_emitters()) path.radiance += segment_emission * path.emission_mis_weight;
        $if (any(path.invalid != 0u, path.zero_throughput())) {
            $break;
        };
        // The upload summary is conservative physical support. A
        // purely absorbing scene cannot reach this continuation.
        if (volumes.scattering())
            $if (collision.scattered) {
                $if (path.bounce == max_depth) {
                    $break;
                };
                const auto position = path.origin + path.direction * collision.distance;
                path.cone_width += collision.distance * path.cone_spread;
                path.cone_spread = min(path.cone_spread + 1.f, 2.f);
                volume::PhaseMixture phase(volumes,
                                           volume::RayPoint{path.origin, path.direction, collision.distance, distance},
                                           path.medium, false, spectral);
                if (queries) queries->extinction_queries += 1u;
                if (lights.count) {
                    auto light = sample_volume_light(
                        lights, light_sampler, scene, position, random.selection_raw,
                        random[dimension(Dimension::light_index)], random[dimension(Dimension::light_u)],
                        random[dimension(Dimension::light_v)], path.invalid, shutter, spectral);
                    $if (all(light.valid, any(has_measure(light.pdf, PdfMeasure::SolidAngle),
                                              has_measure(light.pdf, PdfMeasure::Discrete)))) {
                        const auto evaluation = phase.evaluate(path.direction, light.wi);
                        if (lights.area.count && has_feature(materials.features, MaterialFeature::Cutouts))
                            $if (light.endpoint.hit) {
                                const Ray connection{position, light.wi, 0.f, ray_max};
                                light.radiance *= cutout_coverage(scene, materials, light.endpoint, path.cone_width,
                                                                  path.cone_spread, connection, shutter);
                            };
                        if (stats)
                            $if (light.finite) {
                                stats->connections.direct_connections += 1u;
                            };
                        connect_direct_radiance(
                            scene, materials, volumes, light.shadow, path.cone_width, path.cone_spread,
                            random.shadow_cutout_raw, volume_shadow_seed, path.medium, path.invalid, method, options,
                            shutter, spectral, [&](Float3 tr) {
                                path.radiance += path.throughput * path_color<Color>(evaluation.value) *
                                                 path_color<Color>(light.radiance) * path_color<Color>(tr) *
                                                 (mis_weight(light.pdf, evaluation.pdf) / light.pdf.value);
                            });
                    };
                }
                if (sample.progress && multiple_scattering) {
                    const manifold::Receiver receiver{position, Float3{0.f}, Float3{0.f}, path.medium, nullptr,
                                                       path.cone_width, path.cone_spread};
                    const auto estimate = manifold::connect(env, sample, receiver, path.bounce, path.invalid);
                    $if(sample.progress->pending) { $break; };
                    $if(absolute_max(estimate.radiance) > 0.f) {
                        const auto evaluation = phase.evaluate(path.direction, estimate.direction);
                        sample.progress->prefix += Float3{path.throughput} * evaluation.value * estimate.radiance;
                    };
                }
                if (volumes.has_emitters()) {
                    connect_volume_emitters(volumes, position, sampler, path.invalid,
                                            [&](const auto &light, Var<std::uint32_t> &source_state) {
                                                const auto evaluation = phase.evaluate(path.direction, light.wi);
                                                connect_emission_radiance(
                                                    scene, materials, volumes, position, light.wi, path.cone_width,
                                                    path.cone_spread, path.medium, source_state, path.invalid,
                                                    options.statistics, shutter, spectral, [&](const auto &emitted) {
                                                        path.radiance +=
                                                            path.throughput * path_color<Color>(evaluation.value) *
                                                            path_color<Color>(emitted) *
                                                            (mis_weight(light.pdf, evaluation.pdf) / light.pdf.value);
                                                    });
                                            });
                }

                // Direct-only volume shading terminates a sampled collision
                // after next-event estimation. No phase proposal competes with it.
                if (!multiple_scattering) {
                    path.bounce = max_depth + 1u;
                    return;
                }

                const auto wi =
                    phase.sample(path.direction, random[dimension(Dimension::bsdf_component)],
                                 random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)]);
                const auto evaluation = phase.evaluate(path.direction, wi);
                $if (SOWILO_NUMERICAL_FAILURE_IF(path.invalid, NumericalFailure::VolumePhaseSupport,
                                                 !has_measure(evaluation.pdf, PdfMeasure::SolidAngle))) {
                    $break;
                };
                path.throughput = path.throughput * path_color<Color>(evaluation.value) * (1.f / evaluation.pdf.value);
                if constexpr (std::is_same_v<Color, float>)
                    SOWILO_NUMERICAL_FAILURE_IF(path.invalid, NumericalFailure::VolumeWeightNonFinite,
                                                !isfinite(path.throughput));
                else
                    volume::check_tracking_weight(path.throughput, path.invalid);
                $if (path.invalid != 0u) {
                    $break;
                };
                apply_path_roulette(path, random);
                if (path.history)
                    path.history->begin(position, Float3{0.f}, Float3{0.f}, wi, path.cone_width, path.cone_spread);
                path.previous_position = position;
                path.previous_light_links = 0u;
                path.finite_selection_reference = position;
                path.previous_pdf = evaluation.pdf;

                if (volumes.has_emitters())
                    path.emission_mis_weight = power_heuristic(
                        evaluation.pdf, volume::emission_direction_pdf(volumes, position, wi, path.invalid));
                path.origin = position;
                path.direction = wi;
                path.bounce += 1u;
                $continue;
            };
    }
}

template void record_volume(const PathEnvironment &, SampleContext &, PathState<runes::float3> &, const Hit &, Float,
                            const path_sampling::BounceSamples &, Var<std::uint32_t> &);
template void record_volume(const PathEnvironment &, SampleContext &, PathState<float> &, const Hit &, Float,
                            const path_sampling::BounceSamples &, Var<std::uint32_t> &);

} // namespace sowilo::path_tracing
