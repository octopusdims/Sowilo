#include "core/shader.hpp"
#include "integrator/path_tracing.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include "geometry/ray_offset.hpp"
#include "integrator/medium_boundary.hpp"
#include "integrator/ray_cone.hpp"
#include "integrator/direct_lighting.hpp"
#include "surface/material_scattering.hpp"

namespace sowilo::path_tracing {
namespace {
Float broadened_spread(std::uint32_t features, const dsl::BsdfParameters &material, Float cone_spread) {
    // Opaque visibility does not evaluate coverage and needs no cone broadening.
    Var result = cone_spread;
    if (has_feature(features, MaterialFeature::Cutouts))
        result = minimum(cone_spread + scattering_broadening(features, material), 2.f);
    return result;
}

auto purely_specular_material(const dsl::BsdfParameters &material) {
    return all(any(material.kind == material_tag(MaterialKind::Conductor),
                   material.kind == material_tag(MaterialKind::Dielectric)),
               material.alpha == 0.f);
}

template <class Color>
void direct_contribution(const GeometryResources &scene, const MaterialResources &materials,
                         const dsl::Surface &surface, Value<Color> throughput, const dsl::Evaluation &bsdf, Float3 wi,
                         Float3 emitted, const dsl::Pdf &light_pdf, const Ray &shadow, Float cone_width,
                         Float cone_spread, UInt cutout_seed, Var<Color> &radiance, Var<std::uint32_t> &invalid,
                         ShadowDiagnostic &debug, const VolumeResources &volumes, UInt volume_seed, UInt medium,
                         volume::TransmittanceMethod method, const volume::TransmittanceOptions &options,
                         const runes::Float *shutter, const SpectralContext *spectral,
                         const std::optional<Var<bool>> &source_support) {
    const auto failed = SOWILO_NUMERICAL_FAILURE_IF(
        invalid, NumericalFailure::PathArithmetic,
        any(!finite3(shadow.origin), !finite3(shadow.direction), !(dot3(shadow.direction, shadow.direction) > 0.f)));
    $if (!failed) {
        const auto supported =
            any(has_measure(light_pdf, PdfMeasure::SolidAngle), has_measure(light_pdf, PdfMeasure::Discrete));
        $if (all(supported, source_support ? def(*source_support) : maximum_component(emitted) > 0.f)) {
            record_shadow(scene, surface, shadow, debug, shutter);
        };
        $if (all(supported, maximum_component(bsdf.f) > 0.f, maximum_component(emitted) > 0.f)) {
            connect_direct_radiance(scene, materials, volumes, shadow, cone_width, cone_spread, cutout_seed,
                                    volume_seed, medium, invalid, method, options, shutter, spectral, [&](Float3 tr) {
                                        const auto weight = power_heuristic(light_pdf, mis_pdf(bsdf));
                                        const auto cosine = absolute(dot3(surface.ns, wi));
                                        Value<Color> connection = throughput * path_color<Color>(tr);
                                        const auto contribution = connection * path_color<Color>(bsdf.f) *
                                                                  path_color<Color>(emitted) *
                                                                  (cosine * weight / light_pdf.value);
                                        radiance += contribution;
                                    });
        };
    };
}

} // namespace

template <class Color>
void record_surface(const PathContext &context, const PathRecordRefs &record, const BasicPathStateRefs<Color> &state,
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
    const auto spectral = state.spectral;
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
        cone_width += hit.t * cone_spread;
        Var surface_state{surface_interaction(
            scene, hit, Ray{origin, direction, Float{0.f}, hit.t}, cone_width,
            (materials.features & mask_of({MaterialFeature::SurfaceMapping, MaterialFeature::Anisotropic})) != 0,
            shutter)};
        if (scene.has_medium_interfaces) {
            const auto b = scene.instance_media->read(hit.instance_index);
            $if ((b.w & 1u) != 0u) {
                surface_state.ng = boundary_normal(scene, hit, shutter);
                $if (dot3(surface_state.ns, surface_state.ng) < 0.f) {
                    surface_state.ns = -surface_state.ns;
                };
            };
            $if ((b.w & 2u) != 0u) {
                medium = medium_on_side(scene, hit, surface_state.ng, direction, medium);
                origin = offset_ray_origin(surface_state.position, surface_state.ng, direction,
                                           surface_state.position_error);
                $continue;
            };
        }
        Var material_index = scene.instance_materials->read(hit.instance_index);
        sampler.event("material-mix");
        if (materials.mix_depth)
            material_index = resolve_material(materials, material_index, surface_state, sampler.next_1d());
        map_surface(materials, material_index, surface_state);
        sampler.event("coating-evaluate");
        if (has_feature(materials.features, MaterialFeature::Layered))
            surface_state.scattering_seed = sampler.next_raw();
        const dsl::Surface surface{surface_state};
        const auto receiver_links =
            scene.instance_light_links.empty() ? UInt{0u} : scene.instance_light_links->read(hit.instance_index);
        if (mask)
            $if (bounce == 0u) {
                const std::array normals{surface.ng, surface.ns, surface.raw_ns};
                for (unsigned i = 1; i < 4; ++i)
                    if (mask & (1u << i)) {
                        const auto valid =
                            diagnostic_sums[i].add((normalized(normals[i - 1]) + Float3{1.f}) * (.5f * filter_weight));
                        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !valid);
                    }
            };
        if (debug.enabled) {
            debug.bounce = bounce;
            debug.instance = hit.instance_index;
        }
        const auto material = [&]() -> dsl::BsdfParameters {
            const auto parameters = material_parameters(materials, material_index, surface, spectral);
            if (!scene.has_medium_interfaces) return parameters;
            Var adjusted{parameters};
            const auto boundary = scene.instance_media->read(hit.instance_index);
            const auto refracts = any(parameters.kind == material_tag(MaterialKind::Dielectric),
                                      parameters.kind == material_tag(MaterialKind::DielectricDiffuseTransmission),
                                      parameters.kind == material_tag(MaterialKind::Principled));
            $if (all((boundary.w & 1u) != 0u, refracts)) {
                adjusted.eta = bitcast<float>(boundary.z);
            };
            return adjusted;
        }();
        if (lights.count) {
            const auto previous_links = def(state.previous_light_links);
            const auto emitted = surface_radiance(lights, scene, hit, -direction, shutter, spectral, &previous_links);
            Var weight = 1.f;
            $if (all(has_measure(previous_pdf, PdfMeasure::SolidAngle), maximum_component(emitted) > 0.f)) {
                const auto competing = surface_light_pdf(lights, light_sampler, scene, hit, surface, previous_position,
                                                         finite_selection_reference, invalid);
                // A failed PDF is not an absent MIS competitor.
                $if (invalid != 0u) {
                    $break;
                };
                weight = power_heuristic(previous_pdf, competing);
            };

            radiance += throughput * path_color<Color>(emitted) * weight;
        }
        $if (bounce == max_depth) {
            $break;
        };
        if (lights.count) {
            auto light =
                sample_light(lights, light_sampler, scene, surface, random.selection_raw,
                             random[dimension(Dimension::light_index)], random[dimension(Dimension::light_u)],
                             random[dimension(Dimension::light_v)], invalid, shutter, spectral, &receiver_links);
            $if (light.valid) {
                const auto bsdf = evaluate_material(materials, material_index, material, surface, light.wi, invalid,
                                                    TransportMode::Radiance, spectral);
                const auto shadow_spread = broadened_spread(materials.features, material, cone_spread);
                Var emitted = def(light.radiance);
                if (lights.area.count && has_feature(materials.features, MaterialFeature::Cutouts))
                    $if (light.endpoint.hit) {
                        const Ray connection{surface.position, light.wi, Float{0.f}, Float{ray_max}};
                        const auto coverage = cutout_coverage(scene, materials, light.endpoint, cone_width,
                                                              shadow_spread, connection, shutter);
                        emitted *= coverage;
                        if (light.source_support) *light.source_support = all(*light.source_support, coverage > 0.f);
                    };

                direct_contribution<Color>(scene, materials, surface, throughput, bsdf, light.wi, emitted, light.pdf,
                                           light.shadow, cone_width, shadow_spread, random.shadow_cutout_raw, radiance,
                                           invalid, debug, volumes, volume_shadow_seed,
                                           outgoing_medium(scene, hit, surface, light.wi, medium), method, options,
                                           shutter, spectral, light.source_support);
            };
        }
        if (volumes.has_emitters()) {
            const auto purely_specular = purely_specular_material(material);
            $if (!purely_specular) {
                connect_volume_emitters(
                    volumes, surface.position, sampler, invalid,
                    [&](const auto &light, Var<std::uint32_t> &source_state) {
                        const auto bsdf = evaluate_material(materials, material_index, material, surface, light.wi,
                                                            invalid, TransportMode::Radiance, spectral);
                        const auto density = mis_pdf(bsdf);
                        $if (all(has_measure(density, PdfMeasure::SolidAngle), maximum_component(bsdf.f) > 0.f)) {
                            const auto shadow_origin =
                                offset_ray_origin(surface.position, surface.ng, light.wi, surface.position_error);
                            const auto shadow_spread = broadened_spread(materials.features, material, cone_spread);
                            connect_emission_radiance(
                                scene, materials, volumes, shadow_origin, light.wi, cone_width, shadow_spread,
                                outgoing_medium(scene, hit, surface, light.wi, medium), source_state, invalid,
                                options.statistics, shutter, spectral, [&](const auto &emitted) {
                                    radiance += throughput * path_color<Color>(bsdf.f) * path_color<Color>(emitted) *
                                                (absolute(dot3(surface.ns, light.wi)) *
                                                 power_heuristic(light.pdf, density) / light.pdf.value);
                                });
                        };
                    });
            };
        }

        $if (invalid != 0u) {
            $break;
        };
        sampler.event("coating-scatter");
        if (has_feature(materials.features, MaterialFeature::Layered))
            surface_state.scattering_seed = sampler.next_raw();
        const dsl::Surface scattering_surface{surface_state};
        const auto scattered =
            sample_material(materials, material_index, material, scattering_surface,
                            random[dimension(Dimension::bsdf_component)], random[dimension(Dimension::bsdf_u)],
                            random[dimension(Dimension::bsdf_v)], invalid, TransportMode::Radiance, spectral);
        const auto density = mis_pdf(scattered);
        $if (any(!valid_scatter_pdf(scattered, density), maximum_component(scattered.weight) <= 0.f)) {
            $break;
        };

        const auto length_squared = dot3(scattered.wi, scattered.wi);
        $if (SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                         any(!(length_squared > 0.f), !isfinite(length_squared)))) {
            $break;
        };
        throughput *= path_color<Color>(scattered.weight);
        eta_scale = eta_scale * scattered.eta * scattered.eta;
        const auto finite_throughput = [&] {
            if constexpr (std::is_same_v<Color, float>)
                return isfinite(throughput);
            else
                return finite3(throughput);
        };
        $if (SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                         any(!finite_throughput(), !isfinite(eta_scale)))) {
            $break;
        };
        if constexpr (std::is_same_v<Color, float>)
            $if (throughput == 0.f) {
                $break;
            }; else $if (volume::absolute_max_component(throughput) == 0.f) {
                $break;
            };
        // Radiance-mode refraction stores 1/eta^2 in the sample weight; undo
        // that temporary scale so entering glass does not kill the path.
        apply_path_roulette(bounce, random, throughput, eta_scale);
        previous_position = surface.position;
        state.previous_light_links = receiver_links;
        finite_selection_reference = surface.position;
        previous_pdf = density;
        direction = scattered.wi * (1.f / sqrt(length_squared));
        if (volumes.has_emitters()) {
            emission_mis_weight = 1.f;
            $if (has_measure(density, PdfMeasure::SolidAngle)) {
                emission_mis_weight = power_heuristic(
                    density, volume::emission_direction_pdf(volumes, surface.position, direction, invalid));
            };
        }
        if (scene.has_medium_interfaces)
            $if (transmits(scattered)) {
                medium = outgoing_medium(scene, hit, surface, direction, medium);
            };
        origin = offset_ray_origin(surface.position, surface.ng, direction, surface.position_error);
        scatter_ray_cone(cone_width, cone_spread, surface, scattered,
                         scattering_broadening(materials.features, material));
        $if (SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic,
                                         any(!finite3(origin), !finite3(direction)))) {
            $break;
        };
    }
}

template void record_surface(const PathContext &, const PathRecordRefs &, const PathStateRefs &, const Hit &,
                             const path_sampling::BounceSamples &, Var<std::uint32_t> &);
template void record_surface(const PathContext &, const PathRecordRefs &, const BasicPathStateRefs<float> &,
                             const Hit &, const path_sampling::BounceSamples &, Var<std::uint32_t> &);

} // namespace sowilo::path_tracing
