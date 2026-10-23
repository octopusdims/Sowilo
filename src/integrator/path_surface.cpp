#include "integrator/path_tracing.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include "geometry/ray_offset.hpp"
#include "integrator/medium_boundary.hpp"
#include "integrator/ray_cone.hpp"
#include "integrator/direct_lighting.hpp"
#include "surface/mapping.hpp"

namespace sowilo::path_tracing {
namespace {
Float broadened_spread(std::uint32_t features, const dsl::BsdfParameters &material, F cone_spread) {
    // Opaque visibility does not evaluate coverage and needs no cone broadening.
    Var<float> result = cone_spread;
    if (has_feature(features, MaterialFeature::Cutouts))
        result.store(minimum(cone_spread + scattering_broadening(features, material), 2.f));
    return result.load();
}

auto purely_specular_material(const dsl::BsdfParameters &material) {
    return ((material.kind == material_tag(MaterialKind::Conductor)) |
            (material.kind == material_tag(MaterialKind::Dielectric))) &
           (material.alpha == 0.f);
}

void direct_contribution(const GeometryResources &scene, const MaterialResources &materials,
                         const dsl::Surface &surface, V3 throughput, const dsl::Evaluation &bsdf, V3 wi, V3 emitted,
                         const dsl::Pdf &light_pdf, const Ray &shadow, F cone_width, F cone_spread, UInt cutout_seed,
                         Var<runes::float3> &radiance, Var<std::uint32_t> &invalid, ShadowDiagnostic &debug,
                         const VolumeResources &volumes, UInt volume_seed, UInt medium,
                         volume::TransmittanceMethod method, const volume::TransmittanceOptions &options,
                         const runes::Float *shutter = nullptr) {
    const auto failed = SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                                    !finite3(shadow.origin) | !finite3(shadow.direction) |
                                                        !(dot3(shadow.direction, shadow.direction) > 0.f));
    if_(!failed, [&] {
        const auto supported =
            has_measure(light_pdf, PdfMeasure::SolidAngle) | has_measure(light_pdf, PdfMeasure::Discrete);
        if_(supported & (maximum_component(emitted) > 0.f),
            [&] { record_shadow(scene, surface, shadow, debug, shutter); });
        if_(supported & (maximum_component(bsdf.f) > 0.f) & (maximum_component(emitted) > 0.f), [&] {
            connect_direct_radiance(scene, materials, volumes, shadow, cone_width, cone_spread, cutout_seed,
                                    volume_seed, medium, invalid, method, options, shutter, [&](V3 tr) {
                                        const auto weight = power_heuristic(light_pdf, bsdf.pdf);
                                        const auto cosine = absolute(dot3(surface.ns, wi));
                                        Float3 connection = throughput * tr;
                                        const auto contribution =
                                            scale(connection * bsdf.f * emitted, cosine * weight / light_pdf.value);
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
    const auto &max_depth = context.settings.depth;
    const auto &mask = context.settings.aovs;
    auto &scene = state.scene;
    const auto shutter = state.shutter;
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
    auto &debug = state.debug;
    auto &filter_weight = state.filter_weight;
    auto &method = record.method;
    auto &options = record.options;
    auto &diagnostic_sums = record.diagnostic_sums;

    if (scene.accel.valid()) {
        cone_width.store(cone_width.load() + hit.t * cone_spread.load());
        Var<sowilo::Surface> surface_state{surface_interaction(
            scene, hit, -direction.load(), cone_width.load(),
            (materials.features & mask_of({MaterialFeature::SurfaceMapping, MaterialFeature::Anisotropic})) != 0,
            shutter)};
        if (scene.has_medium_interfaces) {
            const auto b = scene.instance_media->read(hit.instance_index);
            if_((extract<3>(b) & 1u) != 0u, [&] {
                surface_state.ng.store(boundary_normal(scene, hit, shutter));
                if_(dot3(surface_state.ns.load(), surface_state.ng.load()) < 0.f,
                    [&] { surface_state.ns.store(-surface_state.ns.load()); });
            });
            if_((extract<3>(b) & 2u) != 0u, [&] {
                medium.store(medium_on_side(scene, hit, surface_state.ng.load(), direction.load(), medium.load()));
                origin.store(offset_ray_origin(surface_state.position.load(), surface_state.ng.load(), direction.load(),
                                               surface_state.position_error.load()));
                continue_();
            });
        }
        Var<std::uint32_t> material_index = scene.instance_materials->read(hit.instance_index);
        sampler.event("material-mix");
        if (materials.mix_depth)
            material_index.store(
                resolve_material(materials, material_index.load(), surface_state.load(), sampler.next_1d()));
        map_surface(materials, material_index.load(), surface_state);
        sampler.event("coating-evaluate");
        if (materials.features & coating_features) surface_state.scattering_seed.store(sampler.next_raw());
        const auto surface = surface_state.load();
        if (mask)
            if_(bounce.load() == 0u, [&] {
                const std::array normals{surface.ng, surface.ns, surface.raw_ns};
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
        const auto material = [&] {
            const auto parameters = material_parameters(materials, material_index.load(), surface);
            if (!scene.has_medium_interfaces) return parameters;
            Var<sowilo::BsdfParameters> adjusted{parameters};
            const auto boundary = scene.instance_media->read(hit.instance_index);
            if_(((extract<3>(boundary) & 1u) != 0u) & (parameters.kind == material_tag(MaterialKind::Dielectric)),
                [&] { adjusted.eta.store(bitcast<float>(extract<2>(boundary))); });
            return adjusted.load();
        }();
        if (lights.count) {
            const auto emitted = surface_radiance(lights, scene, hit, -direction.load(), shutter);
            Var<float> weight = 1.f;
            if_(has_measure(previous_pdf.load(), PdfMeasure::SolidAngle) & (maximum_component(emitted) > 0.f), [&] {
                const auto competing =
                    surface_light_pdf(lights, light_sampler, scene, hit, surface, previous_position.load(),
                                      finite_selection_reference.load(), invalid);
                // A failed PDF is not an absent MIS competitor.
                if_(invalid.load() != 0u, [&] { break_(); });
                weight.store(power_heuristic(previous_pdf.load(), competing));
            });

            radiance.store(radiance.load() + scale(throughput.load() * emitted, weight.load()));
        }
        if_(bounce.load() == max_depth, [&] { break_(); });
        if (lights.count) {
            const auto light = sample_light(
                lights, light_sampler, scene, surface, random.selection_raw, random[dimension(Dimension::light_index)],
                random[dimension(Dimension::light_u)], random[dimension(Dimension::light_v)], invalid, shutter);
            if_(light.valid.load(), [&] {
                const auto bsdf = evaluate_bsdf(materials.features, material, surface, light.wi.load(),
                                                TransportMode::Radiance, materials.bsdf_candidates);
                const auto shadow_spread = broadened_spread(materials.features, material, cone_spread.load());
                Var<runes::float3> emitted = light.radiance.load();
                if (lights.area.count && has_feature(materials.features, MaterialFeature::Cutouts))
                    if_(light.endpoint.hit.load(), [&] {
                        const Ray connection{surface.position, light.wi.load(), Float{0.f}, Float{ray_max}};
                        emitted.store(scale(emitted.load(),
                                            cutout_coverage(scene, materials, light.endpoint.load(), cone_width.load(),
                                                            shadow_spread, connection, shutter)));
                    });

                direct_contribution(
                    scene, materials, surface, throughput.load(), bsdf, light.wi.load(), emitted.load(),
                    light.pdf.load(), light.shadow.load(), cone_width.load(), shadow_spread,
                    random.shadow_cutout_raw.load(), radiance, invalid, debug, volumes, volume_shadow_seed.load(),
                    outgoing_medium(scene, hit, surface, light.wi.load(), medium.load()), method, options, shutter);
            });
        }
        if (volumes.has_emitters()) {
            const auto purely_specular = purely_specular_material(material);
            if_(!purely_specular, [&] {
                connect_volume_emitters(
                    volumes, surface.position, sampler, invalid,
                    [&](const auto &light, Var<std::uint32_t> &source_state) {
                        const auto bsdf = evaluate_bsdf(materials.features, material, surface, light.wi.load(),
                                                        TransportMode::Radiance, materials.bsdf_candidates);
                        if_(has_measure(bsdf.pdf, PdfMeasure::SolidAngle) & (maximum_component(bsdf.f) > 0.f), [&] {
                            const auto shadow_origin = offset_ray_origin(surface.position, surface.ng, light.wi.load(),
                                                                         surface.position_error);
                            const auto shadow_spread =
                                broadened_spread(materials.features, material, cone_spread.load());
                            connect_emission_radiance(
                                scene, materials, volumes, shadow_origin, light.wi.load(), cone_width.load(),
                                shadow_spread, outgoing_medium(scene, hit, surface, light.wi.load(), medium.load()),
                                source_state, invalid, options.statistics, shutter, [&](const auto &emitted) {
                                    radiance.store(radiance.load() +
                                                   scale(throughput.load() * bsdf.f * emitted,
                                                         absolute(dot3(surface.ns, light.wi.load())) *
                                                             power_heuristic(light.pdf.load(), bsdf.pdf) /
                                                             light.pdf.value.load()));
                                });
                        });
                    });
            });
        }

        if_(invalid.load() != 0u, [&] { break_(); });
        sampler.event("coating-scatter");
        if (materials.features & coating_features) surface_state.scattering_seed.store(sampler.next_raw());
        const auto scattering_surface = surface_state.load();
        const auto scattered =
            sample_bsdf(materials.features, material, scattering_surface, random[dimension(Dimension::bsdf_component)],
                        random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)],
                        TransportMode::Radiance, materials.bsdf_candidates);
        if_(!valid_scatter_pdf(scattered) | (maximum_component(scattered.weight) <= 0.f), [&] { break_(); });

        const auto length_squared = dot3(scattered.wi, scattered.wi);
        if_(SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                        !(length_squared > 0.f) | !isfinite(length_squared)),
            [&] { break_(); });
        throughput.store(throughput.load() * scattered.weight);
        eta_scale.store(eta_scale.load() * scattered.eta * scattered.eta);
        if_(SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                        !finite3(throughput.load()) | !isfinite(eta_scale.load())),
            [&] { break_(); });
        if_(volume::absolute_max_component(throughput.load()) == 0.f, [&] { break_(); });
        // Radiance-mode refraction stores 1/eta^2 in the sample weight; undo
        // that temporary scale so entering glass does not kill the path.
        apply_path_roulette(bounce, random, throughput, eta_scale);
        previous_position.store(surface.position);
        finite_selection_reference.store(surface.position);
        previous_pdf.store(scattered.pdf);
        direction.store(scale(scattered.wi, 1.f / sqrt(length_squared)));
        if (volumes.has_emitters()) {
            emission_mis_weight.store(1.f);
            if_(has_measure(scattered.pdf, PdfMeasure::SolidAngle), [&] {
                emission_mis_weight.store(
                    power_heuristic(scattered.pdf, volume::emission_direction_pdf(volumes, surface.position,
                                                                                  direction.load(), invalid)));
            });
        }
        if (scene.has_medium_interfaces)
            if_(transmits(scattered),
                [&] { medium.store(outgoing_medium(scene, hit, surface, direction.load(), medium.load())); });
        origin.store(offset_ray_origin(surface.position, surface.ng, direction.load(), surface.position_error));
        scatter_ray_cone(cone_width, cone_spread, surface, scattered,
                         scattering_broadening(materials.features, material));
        if_(SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                        !finite3(origin.load()) | !finite3(direction.load())),
            [&] { break_(); });
    }
}

} // namespace sowilo::path_tracing
