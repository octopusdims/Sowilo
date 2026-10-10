#include "integrator/path_tracing.hpp"
#include "integrator/visibility.hpp"
#include "volume/direct_sampling.hpp"
#include "volume/guided_phase.hpp"

namespace sowilo::path_tracing {

void record_volume(const PathContext &context, const PathRecordRefs &record, const PathStateRefs &state, const Hit &hit,
                   const path_sampling::BounceSamples &random, Var<std::uint32_t> &volume_shadow_seed) {
    const auto &materials = context.resources.materials;
    const auto &volumes = context.resources.volumes;
    const auto &lights = context.resources.lights;
    const auto &light_sampler = context.resources.light_sampler;
    const auto &manifold_seeds = context.resources.manifold_seeds;
    const auto &direction_guide = context.resources.volume_direction_guide;
    const auto &max_depth = context.settings.depth;
    const auto &volume_sampling = context.settings.volume_sampling;
    const auto &functional = context.settings.functional;
    const auto &mnee = context.mnee;
    auto &scene = state.scene;
    auto &sampler = state.sampler;
    auto &invalid = state.invalid;
    auto &medium = state.medium;
    auto &bounce = state.bounce;
    auto &origin = state.origin;
    auto &direction = state.direction;
    auto &radiance = state.radiance;
    auto &throughput = state.throughput;
    auto &volume_guide = state.volume_guide;
    auto &previous_position = state.previous_position;
    auto &finite_selection_reference = state.finite_selection_reference;
    auto &eta_scale = state.eta_scale;
    auto &cone_width = state.cone_width;
    auto &cone_spread = state.cone_spread;
    auto &emission_mis_weight = state.emission_mis_weight;
    auto &previous_pdf = state.previous_pdf;
    auto &manifold_path = state.manifold_path;
    auto &pixel = state.pixel;
    auto &first_sample = state.first_sample;
    auto &offset = state.offset;
    auto &fluence = record.fluence;
    auto &stats = record.stats;
    auto &method = record.method;
    auto &options = record.options;
    auto &direct_mis = record.direct_mis;

    if (!volumes.empty()) {
        const auto volume_seed = sampler.next_raw();
        volume_shadow_seed.store(sampler.next_raw());
        Var<float> distance = ray_max;
        if_(hit.hit, [&] { distance.store(hit.t); });
        Var<runes::float3> segment_emission = runes::float3{};
        volume::Collision collision;
        const auto segment_origin = Float3{origin.load()};
        FiniteLightEndpoint endpoint;
        if (direct_mis && lights.count && volumes.scattering)
            endpoint.store(sample_finite_light_endpoint(lights, light_sampler, scene, origin.load(),
                                                        random.selection_raw, random[dimension(Dimension::light_u)],
                                                        random[dimension(Dimension::light_v)]));
        if (!volumes.scattering && !volumes.emissive)
            throughput.store(throughput.load() * volume::transmittance(volumes, origin.load(), direction.load(),
                                                                       distance.load(), volume_seed, invalid,
                                                                       medium.load(), method, options));
        else if (direct_mis) {
            const auto segment = volume::sample_direct_segment(
                volumes, origin.load(), direction.load(), distance.load(), throughput.load(), volume_seed, invalid,
                medium.load(), endpoint.position.load(), endpoint.valid.load(), Bool{bounce.load() < max_depth}, stats);
            throughput.store(segment.continuation.throughput.load());
            collision.store(segment.continuation.collision);
            segment_emission.store(segment.source_radiance.load());
            if (!volumes.has_emitters()) radiance.store(radiance.load() + (segment_emission.load()));
            if_(segment.direct_sample.valid.load() & (invalid.load() == 0u), [&] {
                const auto t = segment.direct_sample.distance.load();
                const auto position = origin.load() + scale(direction.load(), t);
                const auto direct_width = cone_width.load() + t * cone_spread.load();
                const auto direct_spread = minimum(cone_spread.load() + 1.f, 2.f);
                const auto light = evaluate_finite_endpoint(position, endpoint, invalid);
                if_(light.valid.load() & (has_measure(light.pdf.load(), PdfMeasure::SolidAngle) |
                                          has_measure(light.pdf.load(), PdfMeasure::Discrete)),
                    [&] {
                        volume::GuidedPhaseMixture phase(
                            volumes, volume::RayPoint{origin.load(), direction.load(), t, distance.load()},
                            direction_guide, medium.load());
                        if (stats) stats->extinction_queries.store(stats->extinction_queries.load() + (1u));
                        const auto evaluation = phase.evaluate(direction.load(), light.wi.load());
                        Var<runes::float3> emitted = light.radiance.load();
                        if (lights.area.count && has_feature(materials.features, SceneFeature::Cutouts))
                            if_(light.endpoint.hit.load(), [&] {
                                emitted.store(
                                    scale(emitted.load(),
                                          cutout_coverage(scene, materials, light.endpoint.load(), direct_width,
                                                          direct_spread,
                                                          Ray{position, light.wi.load(), Float{0.f}, Float{ray_max}})));
                            });
                        if (stats) stats->direct_connections.store(stats->direct_connections.load() + (1u));
                        const auto tr = connection_transmittance(
                            scene, materials, volumes, light.shadow.load(), direct_width, direct_spread,
                            sampling::pcg_hash(random.shadow_cutout_raw.load() ^ 0x510e527fu),
                            sampling::pcg_hash(volume_shadow_seed.load() ^ 0x9b05688cu), medium.load(), invalid, method,
                            options);
                        radiance.store(radiance.load() + (scale(segment.direct_sample.scattering_weight.load() *
                                                                    evaluation.value * emitted.load() * tr,
                                                                power_heuristic(light.pdf.load(), evaluation.pdf) /
                                                                    light.pdf.value.load())));
                    });
            });
        } else if (volume_sampling == VolumeSamplingKind::Functional) {
            if (functional.guide == FunctionalGuideKind::Rrt) {
                const auto norm = maximum_component(volume_guide.load());
                if_(norm > 0.f, [&] {
                    volume_guide.store(make_float3(extract<0>(volume_guide.load()) / norm,
                                                   extract<1>(volume_guide.load()) / norm,
                                                   extract<2>(volume_guide.load()) / norm));
                });
            }
            const auto sample = volume::sample_functional_segment(
                volumes, origin.load(), direction.load(), distance.load(), throughput.load(), volume_seed, invalid,
                medium.load(), method, Bool{bounce.load() < max_depth},
                [&](F t) { return fluence.at(origin.load() + scale(direction.load(), t)); }, volume_guide.load(),
                functional, options);
            volume_guide.store(volume_guide.load() * sample.guide_factor);
            collision.store(sample.segment.continuation.collision);
            throughput.store(sample.segment.continuation.throughput.load());
            segment_emission.store(sample.segment.source_radiance.load());
            if (!volumes.has_emitters()) radiance.store(radiance.load() + (segment_emission.load()));
        } else {
            const auto segment = volume::sample_collision_segment(
                volumes, origin.load(), direction.load(), distance.load(), throughput.load(), volume_seed, invalid,
                medium.load(), stats, context.settings.sampler == SamplerKind::Sobol);
            throughput.store(segment.continuation.throughput.load());
            collision.store(segment.continuation.collision);
            segment_emission.store(segment.source_radiance.load());
            if (!volumes.has_emitters()) radiance.store(radiance.load() + (segment_emission.load()));
        }
        if (volumes.has_emitters())
            radiance.store(radiance.load() + scale(segment_emission.load(), emission_mis_weight.load()));
        if_((invalid.load() != 0u) | (volume::absolute_max_component(throughput.load()) == 0.f), [&] { break_(); });
        // The upload summary is conservative physical support. A
        // purely absorbing scene cannot reach this continuation.
        if (volumes.scattering)
            if_(collision.scattered.load(), [&] {
                if_(bounce.load() == max_depth, [&] { break_(); });
                const auto position = origin.load() + scale(direction.load(), collision.distance.load());
                cone_width.store(cone_width.load() + (collision.distance.load() * cone_spread.load()));
                cone_spread.store(minimum(cone_spread.load() + 1.f, 2.f));
                volume::GuidedPhaseMixture phase(
                    volumes,
                    volume::RayPoint{origin.load(), direction.load(), collision.distance.load(), distance.load()},
                    direction_guide, medium.load());
                Surface receiver{Float3{position},
                                 Float3{runes::float3{}},
                                 Float3{runes::float3{}},
                                 Float3{-direction.load()},
                                 Float2{runes::float2{}},
                                 Float{0.f},
                                 Float{0.f}};
                if (context.settings.manifold_method == ManifoldMethod::Sms && manifold_seeds.mapped) {
                    receiver.manifold_width.store(cone_width.load());
                    receiver.manifold_spread.store(cone_spread.load());
                }
                if (stats) stats->extinction_queries.store(stats->extinction_queries.load() + (1u));
                if (lights.count) {
                    const auto light = sample_volume_light(lights, light_sampler, scene, position, random.selection_raw,
                                                           random[dimension(Dimension::light_index)],
                                                           random[dimension(Dimension::light_u)],
                                                           random[dimension(Dimension::light_v)], invalid);
                    if_(light.valid.load() & (!Bool{direct_mis} | !light.finite.load()) &
                            (has_measure(light.pdf.load(), PdfMeasure::SolidAngle) |
                             has_measure(light.pdf.load(), PdfMeasure::Discrete)),
                        [&] {
                            const auto evaluation = phase.evaluate(direction.load(), light.wi.load());
                            Var<runes::float3> emitted = light.radiance.load();
                            if (lights.area.count && has_feature(materials.features, SceneFeature::Cutouts))
                                if_(light.endpoint.hit.load(), [&] {
                                    const Ray connection{position, light.wi.load(), Float{0.f}, Float{ray_max}};
                                    emitted.store(
                                        scale(emitted.load(),
                                              cutout_coverage(scene, materials, light.endpoint.load(),
                                                              cone_width.load(), cone_spread.load(), connection)));
                                });
                            if (stats)
                                if_(light.finite.load(),
                                    [&] { stats->direct_connections.store(stats->direct_connections.load() + (1u)); });
                            const auto tr = connection_transmittance(
                                scene, materials, volumes, light.shadow.load(), cone_width.load(), cone_spread.load(),
                                random.shadow_cutout_raw.load(), volume_shadow_seed.load(), medium.load(), invalid,
                                method, options);
                            if_(volume::absolute_max_component(tr) > 0.f, [&] {
                                radiance.store(
                                    radiance.load() +
                                    scale(throughput.load() * evaluation.value * emitted.load() * tr,
                                          power_heuristic(light.pdf.load(), evaluation.pdf) / light.pdf.value.load()));
                            });
                        });
                }
                if (volumes.has_emitters()) {
                    connect_volume_emitters(
                        volumes, position, sampler, invalid, [&](const auto &light, Var<std::uint32_t> &source_state) {
                            const auto evaluation = phase.evaluate(direction.load(), light.wi.load());
                            const auto cutout_seed = sampling::pcg_step(source_state);
                            const auto source_seed = sampling::pcg_step(source_state);
                            const auto emitted = volume_light_radiance(
                                scene, materials, volumes, position, light.wi.load(), cone_width.load(),
                                cone_spread.load(), cutout_seed, source_seed, medium.load(), invalid, method,
                                volume_sampling, functional, options);
                            radiance.store(radiance.load() + scale(throughput.load() * evaluation.value * emitted,
                                                                   power_heuristic(light.pdf.load(), evaluation.pdf) /
                                                                       light.pdf.value.load()));
                        });
                }
                if (mnee) {
                    const auto contribution =
                        connect_manifold(scene, materials, lights, light_sampler, manifold_seeds, receiver,
                                         max_depth - bounce.load() - 1u, random, sampler, state.sms_workspace,
                                         bounce.load(), invalid, [&](const auto &connection) {
                                             const auto evaluation =
                                                 phase.evaluate(direction.load(), connection.path.direction.load());
                                             const auto incident = manifold::incident_radiance(
                                                 scene, materials, volumes, receiver, connection, medium.load(),
                                                 volume_shadow_seed.load(), invalid, method, options);
                                             return throughput.load() * evaluation.value * incident;
                                         });
                    radiance.store(radiance.load() + contribution);
                }
                const auto wi = [&] {
                    if (direction_guide.angular_enabled)
                        return phase.sample(direction.load(), random[dimension(Dimension::bsdf_component)],
                                            random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)],
                                            volume::guide_sample_seed(context.settings.seed, pixel,
                                                                      first_sample + offset, bounce.load()));
                    return phase.sample(direction.load(), random[dimension(Dimension::bsdf_component)],
                                        random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)]);
                }();
                const auto evaluation = phase.evaluate(direction.load(), wi);
                if_(SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumePhaseSupport,
                                                !has_measure(evaluation.pdf, PdfMeasure::SolidAngle)),
                    [&] { break_(); });
                throughput.store(scale(throughput.load() * evaluation.value, 1.f / evaluation.pdf.value));
                volume_guide.store(volume_guide.load() * evaluation.value);
                volume::check_tracking_weight(throughput.load(), invalid);
                if_(invalid.load() != 0u, [&] { break_(); });
                apply_path_roulette(bounce, random, throughput, eta_scale);
                previous_position.store(position);
                finite_selection_reference.store(direct_mis ? Float3{segment_origin} : Float3{position});
                previous_pdf.store(evaluation.pdf);
                if (mnee)
                    manifold_path.start(receiver, wi, max_depth - bounce.load() - 1u,
                                        context.settings.manifold_method == ManifoldMethod::Sms && manifold_seeds.rough,
                                        context.settings.manifold_method == ManifoldMethod::Sms &&
                                            manifold_seeds.mapped);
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

} // namespace sowilo::path_tracing
