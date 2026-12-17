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
        result = min(cone_spread + scattering_broadening(features, material), 2.f);
    return result;
}

auto purely_specular_material(const dsl::BsdfParameters &material) {
    return all(any(material.kind == material_tag(MaterialKind::Conductor),
                   material.kind == material_tag(MaterialKind::Dielectric)),
               material.alpha == 0.f);
}

template <class Color>
void direct_contribution(const PathEnvironment &env, SampleContext &sample, PathState<Color> &path,
                         const dsl::Surface &surface, const dsl::Evaluation &bsdf, const DirectLightSample &light,
                         Float cone_spread, UInt cutout_seed, UInt volume_seed, UInt medium) {
    const Ray shadow = light.shadow;
    const dsl::Pdf light_pdf = light.pdf;
    const Float3 emitted = light.radiance;
    const auto failed = SOWILO_NUMERICAL_FAILURE_IF(
        path.invalid, NumericalFailure::PathArithmetic,
        any(!finite3(shadow.origin), !finite3(shadow.direction), !(dot(shadow.direction, shadow.direction) > 0.f)));
    $if (!failed) {
        const auto supported =
            any(has_measure(light_pdf, PdfMeasure::SolidAngle), has_measure(light_pdf, PdfMeasure::Discrete));
        if (path.debug) {
            const Bool source_support =
                light.source_support ? Bool{*light.source_support} : maximum_component(emitted) > 0.f;
            $if (all(supported, source_support)) {
                record_shadow(env.scene, surface, shadow, *path.debug, sample.shutter());
            };
        }
        $if (all(supported, maximum_component(bsdf.f) > 0.f, maximum_component(emitted) > 0.f)) {
            connect_direct_radiance(
                env.scene, env.resources.materials, env.resources.volumes, shadow, path.cone_width, cone_spread,
                cutout_seed, volume_seed, medium, path.invalid, env.settings.transmittance,
                sample.film.tracking_options(), sample.shutter(), sample.spectral(), [&](Float3 tr) {
                    const auto weight = power_heuristic(light_pdf, mis_pdf(bsdf));
                    const auto cosine = abs(dot(surface.ns, light.wi));
                    Value<Color> connection = path.throughput * path_color<Color>(tr);
                    const auto contribution = connection * path_color<Color>(bsdf.f) * path_color<Color>(emitted) *
                                              (cosine * weight / light_pdf.value);
                    path.radiance += contribution;
                });
        };
    };
}

} // namespace

template <class Color>
void record_surface(const PathEnvironment &env, SampleContext &sample, PathState<Color> &path, const Hit &hit,
                    const path_sampling::BounceSamples &random, Var<std::uint32_t> &volume_shadow_seed) {
    const auto &materials = env.resources.materials;
    const auto &volumes = env.resources.volumes;
    const auto &lights = env.resources.lights;
    const auto &light_sampler = env.resources.light_sampler;
    const auto &max_depth = env.settings.depth;
    const auto &mask = env.settings.aovs;
    const auto &scene = env.scene;
    const auto *shutter = sample.shutter();
    const auto *spectral = sample.spectral();
    auto &sampler = sample.sampler;
    const auto options = sample.film.tracking_options();

    if (scene.accel.valid()) {
        path.cone_width += hit.t * path.cone_spread;
        Var surface_state = surface_interaction(
            scene, hit, Ray{path.origin, path.direction, 0.f, hit.t}, path.cone_width,
            (materials.features & mask_of({MaterialFeature::SurfaceMapping, MaterialFeature::Anisotropic})) != 0,
            shutter);
        if (scene.has_medium_interfaces) {
            const auto b = scene.instance_media->read(hit.instance_index);
            $if ((b.w & 1u) != 0u) {
                surface_state.ng = boundary_normal(scene, hit, shutter);
                $if (dot(surface_state.ns, surface_state.ng) < 0.f) {
                    surface_state.ns = -surface_state.ns;
                };
            };
            $if ((b.w & 2u) != 0u) {
                path.medium = medium_on_side(scene, hit, surface_state.ng, path.direction, path.medium);
                path.origin = offset_ray_origin(surface_state.position, surface_state.ng, path.direction,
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
        const dsl::Surface surface = surface_state;
        const UInt receiver_links =
            scene.instance_light_links.empty() ? 0u : scene.instance_light_links->read(hit.instance_index);
        if (mask)
            $if (path.bounce == 0u) {
                const std::array normals{surface.ng, surface.ns, surface.raw_ns};
                for (unsigned i = 1; i < 4; ++i)
                    if (mask & (1u << i)) {
                        const auto value =
                            (normalize_safe(normals[i - 1], 1e-30f) + 1.f) * (.5f * sample.filter_weight);
                        sample.film.add_aov(i, value, path.invalid);
                    }
            };
        if (path.debug) {
            path.debug->bounce = path.bounce;
            path.debug->instance = hit.instance_index;
        }
        const auto material = [&]() -> dsl::BsdfParameters {
            const auto parameters = material_parameters(materials, material_index, surface, spectral);
            if (!scene.has_medium_interfaces) return parameters;
            Var adjusted = parameters;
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
            const UInt previous_links = path.previous_light_links;
            const auto emitted =
                surface_radiance(lights, scene, hit, -path.direction, shutter, spectral, &previous_links);
            Var weight = 1.f;
            $if (all(has_measure(path.previous_pdf, PdfMeasure::SolidAngle), maximum_component(emitted) > 0.f)) {
                const auto competing =
                    surface_light_pdf(lights, light_sampler, scene, hit, surface, path.previous_position,
                                      path.finite_selection_reference, path.invalid);
                // A failed PDF is not an absent MIS competitor.
                $if (path.invalid != 0u) {
                    $break;
                };
                weight = power_heuristic(path.previous_pdf, competing);
            };

            if (path.history) $if(maximum_component(emitted) > 0.f) {
                    $if(manifold::owns(env, sample, *path.history, hit, surface.position, path.bounce)) { weight = 0.f; };
                };
            path.radiance += path.throughput * path_color<Color>(emitted) * weight;
        }
        $if (path.bounce == max_depth) {
            $break;
        };
        if (lights.count) {
            auto light =
                sample_light(lights, light_sampler, scene, surface, random.selection_raw,
                             random[dimension(Dimension::light_index)], random[dimension(Dimension::light_u)],
                             random[dimension(Dimension::light_v)], path.invalid, shutter, spectral, &receiver_links);
            $if (light.valid) {
                const auto bsdf = evaluate_material(materials, material_index, material, surface, light.wi,
                                                    path.invalid, TransportMode::Radiance, spectral);
                const auto shadow_spread = broadened_spread(materials.features, material, path.cone_spread);
                if (lights.area.count && has_feature(materials.features, MaterialFeature::Cutouts))
                    $if (light.endpoint.hit) {
                        const Ray connection{surface.position, light.wi, 0.f, ray_max};
                        const auto coverage = cutout_coverage(scene, materials, light.endpoint, path.cone_width,
                                                              shadow_spread, connection, shutter);
                        light.radiance *= coverage;
                        if (light.source_support) *light.source_support = all(*light.source_support, coverage > 0.f);
                    };

                direct_contribution(env, sample, path, surface, bsdf, light, shadow_spread, random.shadow_cutout_raw,
                                    volume_shadow_seed, outgoing_medium(scene, hit, surface, light.wi, path.medium));
            };
        }
        if (sample.progress) $if(!purely_specular_material(material)) {
                const manifold::Receiver receiver{surface.position, surface.ng, surface.position_error, path.medium,
                                                  &hit, path.cone_width,
                                                  min(path.cone_spread + scattering_broadening(materials.features, material), 2.f)};
                const auto estimate = manifold::connect(env, sample, receiver, path.bounce, path.invalid);
                $if(sample.progress->pending) { $break; };
                $if(absolute_max(estimate.radiance) > 0.f) {
                    const auto f = evaluate_material(materials, material_index, material, surface, estimate.direction,
                                                     path.invalid, TransportMode::Radiance, spectral);
                    sample.progress->prefix +=
                        Float3{path.throughput} * f.f * abs(dot(surface.ns, estimate.direction)) * estimate.radiance;
                };
            };
        if (volumes.has_emitters()) {
            const auto purely_specular = purely_specular_material(material);
            $if (!purely_specular) {
                connect_volume_emitters(
                    volumes, surface.position, sampler, path.invalid,
                    [&](const auto &light, Var<std::uint32_t> &source_state) {
                        const auto bsdf = evaluate_material(materials, material_index, material, surface, light.wi,
                                                            path.invalid, TransportMode::Radiance, spectral);
                        const auto density = mis_pdf(bsdf);
                        $if (all(has_measure(density, PdfMeasure::SolidAngle), maximum_component(bsdf.f) > 0.f)) {
                            const auto shadow_origin =
                                offset_ray_origin(surface.position, surface.ng, light.wi, surface.position_error);
                            const auto shadow_spread = broadened_spread(materials.features, material, path.cone_spread);
                            connect_emission_radiance(
                                scene, materials, volumes, shadow_origin, light.wi, path.cone_width, shadow_spread,
                                outgoing_medium(scene, hit, surface, light.wi, path.medium), source_state, path.invalid,
                                options.statistics, shutter, spectral, [&](const auto &emitted) {
                                    path.radiance += path.throughput * path_color<Color>(bsdf.f) *
                                                     path_color<Color>(emitted) *
                                                     (abs(dot(surface.ns, light.wi)) *
                                                      power_heuristic(light.pdf, density) / light.pdf.value);
                                });
                        };
                    });
            };
        }

        $if (path.invalid != 0u) {
            $break;
        };
        sampler.event("coating-scatter");
        if (has_feature(materials.features, MaterialFeature::Layered))
            surface_state.scattering_seed = sampler.next_raw();
        const dsl::Surface scattering_surface = surface_state;
        const auto scattered =
            sample_material(materials, material_index, material, scattering_surface,
                            random[dimension(Dimension::bsdf_component)], random[dimension(Dimension::bsdf_u)],
                            random[dimension(Dimension::bsdf_v)], path.invalid, TransportMode::Radiance, spectral);
        const auto density = mis_pdf(scattered);
        $if (any(!valid_scatter_pdf(scattered, density), maximum_component(scattered.weight) <= 0.f)) {
            $break;
        };

        const auto length_squared = dot(scattered.wi, scattered.wi);
        $if (SOWILO_NUMERICAL_FAILURE_IF(path.invalid, NumericalFailure::PathArithmetic,
                                         any(!(length_squared > 0.f), !isfinite(length_squared)))) {
            $break;
        };
        path.throughput *= path_color<Color>(scattered.weight);
        path.eta_scale = path.eta_scale * scattered.eta * scattered.eta;
        const auto finite_throughput = [&] {
            if constexpr (std::is_same_v<Color, float>)
                return isfinite(path.throughput);
            else
                return finite3(path.throughput);
        };
        $if (SOWILO_NUMERICAL_FAILURE_IF(path.invalid, NumericalFailure::PathArithmetic,
                                         any(!finite_throughput(), !isfinite(path.eta_scale)))) {
            $break;
        };
        $if (path.zero_throughput()) {
            $break;
        };
        // Radiance-mode refraction stores 1/eta^2 in the sample weight; undo
        // that temporary scale so entering glass does not kill the path.
        apply_path_roulette(path, random);
        path.previous_position = surface.position;
        path.previous_light_links = receiver_links;
        path.finite_selection_reference = surface.position;
        path.previous_pdf = density;
        path.direction = scattered.wi * (1.f / sqrt(length_squared));
        if (volumes.has_emitters()) {
            path.emission_mis_weight = 1.f;
            $if (has_measure(density, PdfMeasure::SolidAngle)) {
                path.emission_mis_weight = power_heuristic(
                    density, volume::emission_direction_pdf(volumes, surface.position, path.direction, path.invalid));
            };
        }
        if (scene.has_medium_interfaces)
            $if (transmits(scattered)) {
                path.medium = outgoing_medium(scene, hit, surface, path.direction, path.medium);
            };
        path.origin = offset_ray_origin(surface.position, surface.ng, path.direction, surface.position_error);
        scatter_ray_cone(path.cone_width, path.cone_spread, surface, scattered,
                         scattering_broadening(materials.features, material));
        if (path.history) {
            $if (is_delta(scattered)) { path.history->scatter(scene, hit.instance_index, !transmits(scattered)); }
            $else {
                path.history->begin(surface.position, surface.ng, surface.position_error, path.direction,
                                    path.cone_width, path.cone_spread);
            };
        }
        $if (SOWILO_NUMERICAL_FAILURE_IF(path.invalid, NumericalFailure::PathArithmetic,
                                         any(!finite3(path.origin), !finite3(path.direction)))) {
            $break;
        };
    }
}

template void record_surface(const PathEnvironment &, SampleContext &, PathState<runes::float3> &, const Hit &,
                             const path_sampling::BounceSamples &, Var<std::uint32_t> &);
template void record_surface(const PathEnvironment &, SampleContext &, PathState<float> &, const Hit &,
                             const path_sampling::BounceSamples &, Var<std::uint32_t> &);

} // namespace sowilo::path_tracing
