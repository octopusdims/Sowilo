#include "integrator/path_tracing.hpp"
#include "integrator/direct_lighting.hpp"
#include "transport/phase_mixture.hpp"

namespace sowilo::path_tracing {

template <class Color>
void record_volume(const PathContext &context, const PathRecordRefs &record, const BasicPathStateRefs<Color> &state,
                   const Hit &hit, F ray_limit, const path_sampling::BounceSamples &random,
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
        volume_shadow_seed.store(sampler.next_raw());
        Var<float> distance = ray_limit;
        if_(hit.hit, [&] { distance.store(hit.t); });
        Var<Color> segment_emission = Color{};
        volume::Collision collision;
        if (!volumes.scattering() && !volumes.emissive())
            throughput.store(throughput.load() * path_color<Color>(volume::transmittance(
                volumes, origin.load(), direction.load(), distance.load(), volume_seed, invalid, medium.load(), method,
                options, spectral)));
        else {
            const auto segment = volume::sample_collision_segment(
                volumes, origin.load(), direction.load(), distance.load(), volume_color(throughput.load()), volume_seed,
                invalid, medium.load(), queries, events, context.settings.sampler == SamplerKind::Sobol, spectral);
            throughput.store(path_color<Color>(segment.continuation.throughput.load()));
            collision = segment.continuation.collision;
            segment_emission.store(path_color<Color>(segment.source_radiance.load()));
            if (!volumes.has_emitters()) radiance.store(radiance.load() + (segment_emission.load()));
        }
        if (volumes.has_emitters())
            radiance.store(radiance.load() + scale_path_color<Color>(segment_emission.load(), emission_mis_weight.load()));
        const auto zero_throughput = [&] {
            if constexpr (std::is_same_v<Color, float>)
                return throughput.load() == 0.f;
            else
                return volume::absolute_max_component(throughput.load()) == 0.f;
        }();
        if_((invalid.load() != 0u) | zero_throughput, [&] { break_(); });
        // The upload summary is conservative physical support. A
        // purely absorbing scene cannot reach this continuation.
        if (volumes.scattering())
            if_(collision.scattered.load(), [&] {
                if_(bounce.load() == max_depth, [&] { break_(); });
                const auto position = origin.load() + scale(direction.load(), collision.distance.load());
                cone_width.store(cone_width.load() + (collision.distance.load() * cone_spread.load()));
                cone_spread.store(minimum(cone_spread.load() + 1.f, 2.f));
                volume::PhaseMixture phase(
                    volumes,
                    volume::RayPoint{origin.load(), direction.load(), collision.distance.load(), distance.load()},
                    medium.load(), false, spectral);
                if (queries) queries->extinction_queries.store(queries->extinction_queries.load() + (1u));
                if (lights.count) {
                    const auto light = sample_volume_light(lights, light_sampler, scene, position, random.selection_raw,
                                                           random[dimension(Dimension::light_index)],
                                                           random[dimension(Dimension::light_u)],
                                                           random[dimension(Dimension::light_v)], invalid, shutter,
                                                           spectral);
                    if_(light.valid.load() & (has_measure(light.pdf.load(), PdfMeasure::SolidAngle) |
                                              has_measure(light.pdf.load(), PdfMeasure::Discrete)),
                        [&] {
                            const auto evaluation = phase.evaluate(direction.load(), light.wi.load());
                            Var<runes::float3> emitted = light.radiance.load();
                            if (lights.area.count && has_feature(materials.features, MaterialFeature::Cutouts))
                                if_(light.endpoint.hit.load(), [&] {
                                    const Ray connection{position, light.wi.load(), Float{0.f}, Float{ray_max}};
                                    emitted.store(
                                        scale(emitted.load(), cutout_coverage(scene, materials, light.endpoint.load(),
                                                                              cone_width.load(), cone_spread.load(),
                                                                              connection, shutter)));
                                });
                            if (connections)
                                if_(light.finite.load(), [&] {
                                    connections->direct_connections.store(connections->direct_connections.load() +
                                                                          (1u));
                                });
                            connect_direct_radiance(
                                scene, materials, volumes, light.shadow.load(), cone_width.load(), cone_spread.load(),
                                random.shadow_cutout_raw.load(), volume_shadow_seed.load(), medium.load(), invalid,
                                method, options, shutter, spectral, [&](V3 tr) {
                                    radiance.store(radiance.load() + scale_path_color<Color>(
                                        throughput.load() * path_color<Color>(evaluation.value) *
                                            path_color<Color>(emitted.load()) * path_color<Color>(tr),
                                        mis_weight(light.pdf.load(), evaluation.pdf) / light.pdf.value.load()));
                                });
                        });
                }
                if (volumes.has_emitters()) {
                    connect_volume_emitters(
                        volumes, position, sampler, invalid, [&](const auto &light, Var<std::uint32_t> &source_state) {
                            const auto evaluation = phase.evaluate(direction.load(), light.wi.load());
                            connect_emission_radiance(
                                scene, materials, volumes, position, light.wi.load(), cone_width.load(),
                                cone_spread.load(), medium.load(), source_state, invalid, options.statistics, shutter,
                                spectral, [&](const auto &emitted) {
                                    radiance.store(radiance.load() + scale_path_color<Color>(
                                        throughput.load() * path_color<Color>(evaluation.value) *
                                            path_color<Color>(emitted),
                                        mis_weight(light.pdf.load(), evaluation.pdf) / light.pdf.value.load()));
                                });
                        });
                }

                // Direct-only volume shading terminates a sampled collision
                // after next-event estimation. No phase proposal competes with it.
                if (!multiple_scattering) {
                    bounce.store(max_depth + 1u);
                    return;
                }

                const auto wi =
                    phase.sample(direction.load(), random[dimension(Dimension::bsdf_component)],
                                 random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)]);
                const auto evaluation = phase.evaluate(direction.load(), wi);
                if_(SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumePhaseSupport,
                                                !has_measure(evaluation.pdf, PdfMeasure::SolidAngle)),
                    [&] { break_(); });
                throughput.store(scale_path_color<Color>(throughput.load() * path_color<Color>(evaluation.value),
                                                        1.f / evaluation.pdf.value));
                if constexpr (std::is_same_v<Color, float>)
                    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeWeightNonFinite,
                                                !isfinite(throughput.load()));
                else
                    volume::check_tracking_weight(throughput.load(), invalid);
                if_(invalid.load() != 0u, [&] { break_(); });
                apply_path_roulette(bounce, random, throughput, eta_scale);
                previous_position.store(position);
                state.previous_light_links = 0u;
                finite_selection_reference.store(Float3{position});
                previous_pdf.store(evaluation.pdf);

                if (volumes.has_emitters())
                    emission_mis_weight.store(power_heuristic(
                        evaluation.pdf, volume::emission_direction_pdf(volumes, position, wi, invalid)));
                origin.store(position);
                direction.store(wi);
                bounce.store(bounce.load() + (1u));
                continue_();
            });
    }
}

template void record_volume(const PathContext &, const PathRecordRefs &, const PathStateRefs &, const Hit &, F,
                            const path_sampling::BounceSamples &, Var<std::uint32_t> &);
template void record_volume(const PathContext &, const PathRecordRefs &, const BasicPathStateRefs<float> &,
                            const Hit &, F, const path_sampling::BounceSamples &, Var<std::uint32_t> &);

} // namespace sowilo::path_tracing
