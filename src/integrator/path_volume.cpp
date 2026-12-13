#include "core/shader.hpp"
#include "integrator/path_tracing.hpp"
#include "integrator/direct_lighting.hpp"
#include "transport/phase_mixture.hpp"

namespace sowilo::path_tracing {

template <class Color>
void record_volume(const PathContext &context, const PathRecordRefs &record, const BasicPathStateRefs<Color> &state,
                   const Hit &hit, Float ray_limit, const path_sampling::BounceSamples &random,
                   Var<std::uint32_t> &volume_shadow_seed) {
    const auto &materials = context.resources.materials;
    const auto &volumes = context.resources.volumes;
    const auto &lights = context.resources.lights;
    const auto &light_sampler = context.resources.light_sampler;
    const auto &max_depth = context.settings.depth;
    const auto multiple_scattering = context.settings.volume_multiple_scattering;
    const auto mis_weight = [&](const dsl::Pdf &light, const dsl::Pdf &phase) {
        return power_heuristic(light, multiple_scattering ? phase : solid_angle_pdf(Float{0.f}));
    };
    auto &scene = state.scene;
    const auto shutter = state.shutter;
    const auto *spectral = state.spectral;
    auto &sampler = state.sampler;
    auto &invalid = state.invalid;
    auto &medium = state.medium;
    auto &bounce = state.bounce;
    auto &origin = state.origin;
    auto &direction = state.direction;
    auto &radiance = state.radiance;
    auto &throughput = state.throughput;
    auto &previous_position = state.previous_position;
    auto &finite_selection_reference = state.finite_selection_reference;
    auto &eta_scale = state.eta_scale;
    auto &cone_width = state.cone_width;
    auto &cone_spread = state.cone_spread;
    auto &emission_mis_weight = state.emission_mis_weight;
    auto &previous_pdf = state.previous_pdf;
    auto &queries = record.queries;
    auto &events = record.events;
    auto &connections = record.connections;
    auto &method = record.method;
    auto &options = record.options;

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
            throughput *= path_color<Color>(volume::transmittance(volumes, origin, direction, distance, volume_seed,
                                                                  invalid, medium, method, options, spectral));
        else {
            const auto segment = volume::sample_collision_segment(
                volumes, origin, direction, distance, Float3{throughput}, volume_seed, invalid, medium, queries, events,
                context.settings.sampler == SamplerKind::Sobol, spectral);
            throughput = path_color<Color>(segment.continuation.throughput);
            collision = segment.continuation.collision;
            segment_emission = path_color<Color>(segment.source_radiance);
            if (!volumes.has_emitters()) radiance += segment_emission;
        }
        if (volumes.has_emitters()) radiance += segment_emission * emission_mis_weight;
        const auto zero_throughput = [&] {
            if constexpr (std::is_same_v<Color, float>)
                return throughput == 0.f;
            else
                return volume::absolute_max_component(throughput) == 0.f;
        }();
        $if (any(invalid != 0u, zero_throughput)) {
            $break;
        };
        // The upload summary is conservative physical support. A
        // purely absorbing scene cannot reach this continuation.
        if (volumes.scattering())
            $if (collision.scattered) {
                $if (bounce == max_depth) {
                    $break;
                };
                const auto position = origin + direction * collision.distance;
                cone_width += collision.distance * cone_spread;
                cone_spread = minimum(cone_spread + 1.f, 2.f);
                volume::PhaseMixture phase(volumes, volume::RayPoint{origin, direction, collision.distance, distance},
                                           medium, false, spectral);
                if (queries) queries->extinction_queries += 1u;
                if (lights.count) {
                    const auto light = sample_volume_light(
                        lights, light_sampler, scene, position, random.selection_raw,
                        random[dimension(Dimension::light_index)], random[dimension(Dimension::light_u)],
                        random[dimension(Dimension::light_v)], invalid, shutter, spectral);
                    $if (all(light.valid, any(has_measure(light.pdf, PdfMeasure::SolidAngle),
                                              has_measure(light.pdf, PdfMeasure::Discrete)))) {
                        const auto evaluation = phase.evaluate(direction, light.wi);
                        Var emitted = def(light.radiance);
                        if (lights.area.count && has_feature(materials.features, MaterialFeature::Cutouts))
                            $if (light.endpoint.hit) {
                                const Ray connection{position, light.wi, Float{0.f}, Float{ray_max}};
                                emitted *= cutout_coverage(scene, materials, light.endpoint, cone_width, cone_spread,
                                                           connection, shutter);
                            };
                        if (connections)
                            $if (light.finite) {
                                connections->direct_connections += 1u;
                            };
                        connect_direct_radiance(
                            scene, materials, volumes, light.shadow, cone_width, cone_spread, random.shadow_cutout_raw,
                            volume_shadow_seed, medium, invalid, method, options, shutter, spectral, [&](Float3 tr) {
                                radiance += throughput * path_color<Color>(evaluation.value) *
                                            path_color<Color>(emitted) * path_color<Color>(tr) *
                                            (mis_weight(light.pdf, evaluation.pdf) / light.pdf.value);
                            });
                    };
                }
                if (volumes.has_emitters()) {
                    connect_volume_emitters(
                        volumes, position, sampler, invalid, [&](const auto &light, Var<std::uint32_t> &source_state) {
                            const auto evaluation = phase.evaluate(direction, light.wi);
                            connect_emission_radiance(
                                scene, materials, volumes, position, light.wi, cone_width, cone_spread, medium,
                                source_state, invalid, options.statistics, shutter, spectral, [&](const auto &emitted) {
                                    radiance += throughput * path_color<Color>(evaluation.value) *
                                                path_color<Color>(emitted) *
                                                (mis_weight(light.pdf, evaluation.pdf) / light.pdf.value);
                                });
                        });
                }

                // Direct-only volume shading terminates a sampled collision
                // after next-event estimation. No phase proposal competes with it.
                if (!multiple_scattering) {
                    bounce = max_depth + 1u;
                    return;
                }

                const auto wi =
                    phase.sample(direction, random[dimension(Dimension::bsdf_component)],
                                 random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)]);
                const auto evaluation = phase.evaluate(direction, wi);
                $if (SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumePhaseSupport,
                                                 !has_measure(evaluation.pdf, PdfMeasure::SolidAngle))) {
                    $break;
                };
                throughput = throughput * path_color<Color>(evaluation.value) * (1.f / evaluation.pdf.value);
                if constexpr (std::is_same_v<Color, float>)
                    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeWeightNonFinite,
                                                !isfinite(throughput));
                else
                    volume::check_tracking_weight(throughput, invalid);
                $if (invalid != 0u) {
                    $break;
                };
                apply_path_roulette(bounce, random, throughput, eta_scale);
                previous_position = position;
                state.previous_light_links = 0u;
                finite_selection_reference = Float3{position};
                previous_pdf = evaluation.pdf;

                if (volumes.has_emitters())
                    emission_mis_weight =
                        power_heuristic(evaluation.pdf, volume::emission_direction_pdf(volumes, position, wi, invalid));
                origin = position;
                direction = wi;
                bounce += 1u;
                $continue;
            };
    }
}

template void record_volume(const PathContext &, const PathRecordRefs &, const PathStateRefs &, const Hit &, Float,
                            const path_sampling::BounceSamples &, Var<std::uint32_t> &);
template void record_volume(const PathContext &, const PathRecordRefs &, const BasicPathStateRefs<float> &, const Hit &,
                            Float, const path_sampling::BounceSamples &, Var<std::uint32_t> &);

} // namespace sowilo::path_tracing
