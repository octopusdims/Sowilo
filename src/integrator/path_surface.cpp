#include "integrator/path_tracing.hpp"
#include "geometry/interaction.hpp"
#include "geometry/ray_offset.hpp"
#include "integrator/medium_boundary.hpp"
#include "integrator/ray_cone.hpp"
#include "integrator/visibility.hpp"
#include "surface/mapping.hpp"

namespace sowilo::path_tracing {
namespace {
Float scattering_broadening(std::uint32_t features, const BsdfParameters &material) {
    Var<float> result = 1.f;
    Var<float> alpha = material.alpha.load();
    if (has_feature(features, SceneFeature::Anisotropic)) alpha.store(maximum(alpha.load(), alpha_y(material)));
    if (has_feature(features, SceneFeature::Plastic))
        if_(material.kind.load() == material_tag(MaterialKind::Plastic),
            [&] { result.store(2.f * sqrt(alpha.load())); });
    if (has_feature(features, SceneFeature::Conductor))
        if_(material.kind.load() == material_tag(MaterialKind::Conductor),
            [&] { result.store(2.f * sqrt(alpha.load())); });
    return result.load();
}

Float broadened_spread(std::uint32_t features, const BsdfParameters &material, F cone_spread) {
    // Opaque visibility does not evaluate coverage and needs no cone broadening.
    Var<float> result = cone_spread;
    if (has_feature(features, SceneFeature::Cutouts))
        result.store(minimum(cone_spread + scattering_broadening(features, material), 2.f));
    return result.load();
}

template <typename Material> auto purely_specular_material(const Material &material) {
    return ((material.kind.load() == material_tag(MaterialKind::Conductor)) |
            (material.kind.load() == material_tag(MaterialKind::Dielectric))) &
           (material.alpha.load() == 0.f);
}

void direct_contribution(const GpuScene &scene, const GpuMaterials &materials, const Surface &surface, V3 throughput,
                         const Evaluation &bsdf, V3 wi, V3 emitted, const Pdf &light_pdf, const Ray &shadow,
                         F cone_width, F cone_spread, UInt cutout_seed, Var<runes::float3> &radiance,
                         Var<std::uint32_t> &invalid, ShadowDiagnostic &debug, const GpuVolumes &volumes,
                         UInt volume_seed, UInt medium, volume::TransmittanceMethod method,
                         const volume::TransmittanceOptions &options) {
    const auto failed = SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                                    !finite3(shadow.origin) | !finite3(shadow.direction) |
                                                        !(dot3(shadow.direction, shadow.direction) > 0.f));
    if_(!failed, [&] {
        const auto supported =
            has_measure(light_pdf, PdfMeasure::SolidAngle) | has_measure(light_pdf, PdfMeasure::Discrete);
        if_(supported & (maximum_component(emitted) > 0.f), [&] { record_shadow(scene, surface, shadow, debug); });
        if_(supported & (maximum_component(bsdf.f.load()) > 0.f) & (maximum_component(emitted) > 0.f), [&] {
            const auto tr = connection_transmittance(scene, materials, volumes, shadow, cone_width, cone_spread,
                                                     cutout_seed, volume_seed, medium, invalid, method, options);
            if_(volume::absolute_max_component(tr) > 0.f, [&] {
                const auto weight = power_heuristic(light_pdf, bsdf.pdf.load());
                const auto cosine = absolute(dot3(surface.ns.load(), wi));
                Float3 connection = throughput * tr;
                const auto contribution =
                    scale(connection * bsdf.f.load() * emitted, cosine * weight / light_pdf.value);
                radiance.store(radiance.load() + contribution);
            });
        });
    });
}

} // namespace

void record_surface(const PathContext &context, const PathRecordRefs &record, const PathStateRefs &state,
                    const Hit &hit, const path_sampling::BounceSamples &random,
                    Var<std::uint32_t> &volume_shadow_seed) {
    const auto &materials = context.resources.materials;
    const auto &volumes = context.resources.volumes;
    const auto &lights = context.resources.lights;
    const auto &light_sampler = context.resources.light_sampler;
    const auto &manifold_seeds = context.resources.manifold_seeds;
    const auto &max_depth = context.settings.depth;
    const auto &mask = context.settings.aovs;
    const auto &volume_sampling = context.settings.volume_sampling;
    const auto &functional = context.settings.functional;
    const auto &mnee = context.mnee;
    const bool rough_sms = context.settings.manifold_method == ManifoldMethod::Sms && manifold_seeds.rough;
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
    auto &debug = state.debug;
    auto &filter_weight = state.filter_weight;
    auto &method = record.method;
    auto &options = record.options;
    auto &diagnostic_sums = record.diagnostic_sums;

    if (scene.accel.valid()) {
        cone_width.store(cone_width.load() + hit.t * cone_spread.load());
        auto surface = surface_interaction(
            scene, hit, -direction.load(), cone_width.load(),
            (materials.features & mask_of({SceneFeature::SurfaceMapping, SceneFeature::Anisotropic})) != 0);
        if (scene.has_medium_interfaces) {
            const auto b = scene.instance_media->read(hit.instance_index);
            if_((extract<3>(b) & 1u) != 0u, [&] {
                surface.ng.store(boundary_normal(scene, hit));
                if_(dot3(surface.ns.load(), surface.ng.load()) < 0.f, [&] { surface.ns.store(-surface.ns.load()); });
            });
            if_((extract<3>(b) & 2u) != 0u, [&] {
                medium.store(medium_on_side(scene, hit, surface.ng.load(), direction.load(), medium.load()));
                origin.store(offset_ray_origin(surface.position.load(), surface.ng.load(), direction.load(),
                                               surface.position_error.load()));
                continue_();
            });
        }
        Var<std::uint32_t> material_index = scene.instance_materials->read(hit.instance_index);
        if (materials.mix_depth)
            material_index.store(resolve_material(materials, material_index.load(), surface, sampler.next_1d()));
        map_surface(materials, material_index.load(), surface);
        if (materials.features & coating_features) surface.scattering_seed.store(sampler.next_raw());
        if (mask)
            if_(bounce.load() == 0u, [&] {
                const std::array normals{surface.ng.load(), surface.ns.load(), surface.raw_ns.load()};
                for (unsigned i = 1; i < 4; ++i)
                    if (mask & (1u << i)) {
                        const auto valid = diagnostic_sums[i].add(
                            scale(normalized(normals[i - 1]) + Float3{runes::float3{1, 1, 1}}, .5f * filter_weight));
                        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !valid);
                    }
            });
        if (debug.enabled) {
            debug.bounce.store(bounce.load());
            debug.instance.store(hit.instance_index);
        }
        auto material = material_parameters(materials, material_index.load(), surface);
        if (scene.has_medium_interfaces) {
            const auto b = scene.instance_media->read(hit.instance_index);
            if_(((extract<3>(b) & 1u) != 0u) & (material.kind.load() == material_tag(MaterialKind::Dielectric)),
                [&] { material.eta.store(bitcast<float>(extract<2>(b))); });
        }
        if (lights.count) {
            const auto emitted = surface_radiance(lights, scene, hit, -direction.load());
            Var<float> weight = 1.f;
            if_(has_measure(previous_pdf.load(), PdfMeasure::SolidAngle) & (maximum_component(emitted) > 0.f), [&] {
                const auto competing =
                    surface_light_pdf(lights, light_sampler, scene, hit, surface, previous_position.load(),
                                      finite_selection_reference.load(), invalid);
                // A failed PDF is not an absent MIS competitor.
                if_(invalid.load() != 0u, [&] { break_(); });
                weight.store(power_heuristic(previous_pdf.load(), competing));
            });
            if (mnee)
                if_(maximum_component(emitted) > 0.f, [&] {
                    if (context.settings.manifold_method == ManifoldMethod::Sms) {
                        const auto seed = sampler.next_raw();
                        if_(sms::owns(scene, materials, manifold_seeds, manifold_path,
                                      manifold::Target{surface.position.load(), surface.ng.load()}, seed),
                            [&] { weight.store(0.f); });
                    } else {
                        if_(manifold_path.owns(scene, materials, manifold_seeds, surface), [&] { weight.store(0.f); });
                    }
                });
            radiance.store(radiance.load() + scale(throughput.load() * emitted, weight.load()));
        }
        if_(bounce.load() == max_depth, [&] { break_(); });
        if (lights.count) {
            const auto light = sample_light(
                lights, light_sampler, scene, surface, random.selection_raw, random[dimension(Dimension::light_index)],
                random[dimension(Dimension::light_u)], random[dimension(Dimension::light_v)], invalid);
            if_(light.valid.load(), [&] {
                const auto bsdf = evaluate_bsdf(materials.features, material, surface, light.wi.load());
                const auto shadow_spread = broadened_spread(materials.features, material, cone_spread.load());
                Var<runes::float3> emitted = light.radiance.load();
                if (lights.area.count && has_feature(materials.features, SceneFeature::Cutouts))
                    if_(light.endpoint.hit.load(), [&] {
                        const Ray connection{surface.position.load(), light.wi.load(), Float{0.f}, Float{ray_max}};
                        emitted.store(
                            scale(emitted.load(), cutout_coverage(scene, materials, light.endpoint.load(),
                                                                  cone_width.load(), shadow_spread, connection)));
                    });
                if (mnee && rough_sms) {
                    if_(manifold_path.active.load() & manifold::supported(scene, materials, hit, material, true) &
                            has_measure(bsdf.pdf.load(), PdfMeasure::SolidAngle),
                        [&] {
                            manifold::PathState candidate;
                            candidate.store(manifold_path);
                            auto last = null_scatter();
                            last.wi.store(light.wi.load());
                            last.pdf.store(bsdf.pdf.load());
                            last.flags.store(static_cast<unsigned>(ScatterFlags::Reflection));
                            if_(transmission_hemisphere(surface, light.wi.load()),
                                [&] { last.flags.store(static_cast<unsigned>(ScatterFlags::Transmission)); });
                            candidate.scatter(scene, materials, hit, surface, material, last, UInt{0u}, true);
                            const auto endpoint = sample_finite_light_endpoint(
                                lights, light_sampler, scene, surface.position.load(), random.selection_raw,
                                random[dimension(Dimension::light_u)], random[dimension(Dimension::light_v)]);
                            Var<runes::float3> normal = endpoint.normal.load();
                            if_(endpoint.source_kind.load() == static_cast<unsigned>(LightKind::Analytic), [&] {
                                // Match SMS's canonical point/spot constraint
                                // plane at the original receiver, not this caster.
                                normal.store(
                                    normalized(manifold_path.receiver.position.load() - endpoint.position.load()));
                            });
                            if_(!light.finite.load(), [&] { normal.store(light.wi.load()); });
                            const manifold::Target target{endpoint.position.load(), normal.load(),
                                                          !light.finite.load()};
                            const auto gate = sampler.next_raw();
                            if_(sms::owns(scene, materials, manifold_seeds, candidate, target, gate),
                                [&] { emitted.store(runes::float3{}); });
                        });
                }
                direct_contribution(
                    scene, materials, surface, throughput.load(), bsdf, light.wi.load(), emitted.load(),
                    light.pdf.load(), light.shadow.load(), cone_width.load(), shadow_spread,
                    random.shadow_cutout_raw.load(), radiance, invalid, debug, volumes, volume_shadow_seed.load(),
                    outgoing_medium(scene, hit, surface, light.wi.load(), medium.load()), method, options);
            });
        }
        if (volumes.has_emitters()) {
            const auto purely_specular = purely_specular_material(material);
            if_(!purely_specular, [&] {
                connect_volume_emitters(
                    volumes, surface.position.load(), sampler, invalid,
                    [&](const auto &light, Var<std::uint32_t> &source_state) {
                        const auto bsdf = evaluate_bsdf(materials.features, material, surface, light.wi.load());
                        if_(has_measure(bsdf.pdf.load(), PdfMeasure::SolidAngle) &
                                (maximum_component(bsdf.f.load()) > 0.f),
                            [&] {
                                const auto shadow_origin =
                                    offset_ray_origin(surface.position.load(), surface.ng.load(), light.wi.load(),
                                                      surface.position_error.load());
                                const auto shadow_spread =
                                    broadened_spread(materials.features, material, cone_spread.load());
                                const auto cutout_seed = sampling::pcg_step(source_state);
                                const auto source_seed = sampling::pcg_step(source_state);
                                const auto emitted = volume_light_radiance(
                                    scene, materials, volumes, shadow_origin, light.wi.load(), cone_width.load(),
                                    shadow_spread, cutout_seed, source_seed,
                                    outgoing_medium(scene, hit, surface, light.wi.load(), medium.load()), invalid,
                                    method, volume_sampling, functional, options);
                                radiance.store(radiance.load() +
                                               scale(throughput.load() * bsdf.f.load() * emitted,
                                                     absolute(dot3(surface.ns.load(), light.wi.load())) *
                                                         power_heuristic(light.pdf.load(), bsdf.pdf.load()) /
                                                         light.pdf.value.load()));
                            });
                    });
            });
        }
        if (mnee) {
            const auto purely_specular = purely_specular_material(material);
            Var<bool> receiver = !purely_specular;
            if (rough_sms)
                receiver.store(receiver.load() & (!manifold_path.active.load() |
                                                  !manifold::supported(scene, materials, hit, material, true)));
            if_(receiver.load(), [&] {
                const auto contribution = connect_manifold(
                    scene, materials, lights, light_sampler, manifold_seeds, surface, max_depth - bounce.load() - 1u,
                    random, sampler, state.sms_workspace, bounce.load(), invalid, [&](const auto &connection) {
                        Var<runes::float3> value = runes::float3{};
                        const auto wi = connection.path.direction.load();
                        const auto evaluation = evaluate_bsdf(materials.features, material, surface, wi);
                        if_(maximum_component(evaluation.f.load()) > 0.f, [&] {
                            const auto incident =
                                manifold::incident_radiance(scene, materials, volumes, surface, connection,
                                                            outgoing_medium(scene, hit, surface, wi, medium.load()),
                                                            volume_shadow_seed.load(), invalid, method, options);
                            value.store(scale(throughput.load() * evaluation.f.load() * incident,
                                              absolute(dot3(surface.ns.load(), wi))));
                        });
                        return value.load();
                    });
                radiance.store(radiance.load() + contribution);
            });
        }
        if_(invalid.load() != 0u, [&] { break_(); });
        if (materials.features & coating_features) surface.scattering_seed.store(sampler.next_raw());
        const auto scattered =
            sample_bsdf(materials.features, material, surface, random[dimension(Dimension::bsdf_component)],
                        random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)]);
        if_(!valid_scatter_pdf(scattered) | (maximum_component(scattered.weight.load()) <= 0.f), [&] { break_(); });
        if (mnee)
            manifold_path.scatter(scene, materials, hit, surface, material, scattered, max_depth - bounce.load() - 1u,
                                  rough_sms);
        const auto length_squared = dot3(scattered.wi.load(), scattered.wi.load());
        if_(SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                        !(length_squared > 0.f) | !isfinite(length_squared)),
            [&] { break_(); });
        throughput.store(throughput.load() * scattered.weight.load());
        volume_guide.store(volume_guide.load() * scattered.weight.load());
        eta_scale.store(eta_scale.load() * scattered.eta.load() * scattered.eta.load());
        if_(SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                        !finite3(throughput.load()) | !isfinite(eta_scale.load())),
            [&] { break_(); });
        if_(volume::absolute_max_component(throughput.load()) == 0.f, [&] { break_(); });
        // Radiance-mode refraction stores 1/eta^2 in the sample weight; undo
        // that temporary scale so entering glass does not kill the path.
        apply_path_roulette(bounce, random, throughput, eta_scale);
        previous_position.store(surface.position.load());
        finite_selection_reference.store(surface.position.load());
        previous_pdf.store(scattered.pdf.load());
        direction.store(scale(scattered.wi.load(), 1.f / sqrt(length_squared)));
        if (volumes.has_emitters()) {
            emission_mis_weight.store(1.f);
            if_(has_measure(scattered.pdf.load(), PdfMeasure::SolidAngle), [&] {
                emission_mis_weight.store(power_heuristic(
                    scattered.pdf.load(),
                    volume::emission_direction_pdf(volumes, surface.position.load(), direction.load(), invalid)));
            });
        }
        if (scene.has_medium_interfaces)
            if_(transmits(scattered),
                [&] { medium.store(outgoing_medium(scene, hit, surface, direction.load(), medium.load())); });
        origin.store(offset_ray_origin(surface.position.load(), surface.ng.load(), direction.load(),
                                       surface.position_error.load()));
        scatter_ray_cone(cone_width, cone_spread, surface, scattered,
                         scattering_broadening(materials.features, material));
        if_(SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                        !finite3(origin.load()) | !finite3(direction.load())),
            [&] { break_(); });
    }
}

} // namespace sowilo::path_tracing
