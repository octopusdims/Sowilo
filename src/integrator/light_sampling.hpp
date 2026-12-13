#pragma once
#include "core/shader.hpp"
#include "core/numerical_diagnostics.hpp"
#include "surface/scattering.hpp"
#include "light/light_sample_reference.hpp"

#include "light/light_set.hpp"
#include "sampler/light/selection.hpp"
#include "light/area_sampling.hpp"
#include "light/analytic_sampling.hpp"
#include "light/environment_sampling.hpp"
#include <optional>

namespace sowilo::dsl {

// The light layer combines discrete light selection and conditional direction
// sampling. Extended lights use solid-angle PDFs; analytic lights use discrete
// probabilities, retaining their incompatible measure through MIS.
inline Pdf selected_light_pdf(const Pdf &conditional, Float pmf) {
    Var density = 0.f;
    $if (has_measure(conditional, PdfMeasure::SolidAngle)) {
        density = conditional.value * pmf;
    };
    return solid_angle_pdf(density);
}
inline Pdf selected_light_pdf(const Pdf &conditional, float pmf) { return selected_light_pdf(conditional, Float{pmf}); }

inline Pdf checked_light_area_pdf(const Pdf &area, Float distance_squared, Float cosine, Var<std::uint32_t> &invalid) {
    Var density = 0.f;
    $if (all(has_measure(area, PdfMeasure::Area), distance_squared > 0.f, isfinite(distance_squared), cosine > 0.f,
             isfinite(cosine))) {
        density = area.value * distance_squared / cosine;
        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(density));
    };
    return solid_angle_pdf(density);
}

struct DirectLightSample {
    Var<bool> valid = false;
    // Classification of the selected source, independent of receiver validity.
    Var<bool> finite = false;
    Var<runes::float3> wi = runes::float3{}, radiance = runes::float3{};
    PdfState pdf = solid_angle_pdf(Float{0.f});
    RayState shadow;
    // Area endpoint for texture coverage; t is the unoffset world distance.
    HitState endpoint;
    // Shadow diagnostics classify the connection even outside a source's band.
    std::optional<Var<bool>> source_support;
};

template <class Position, class Normal, class Error>
inline DirectLightSample
sample_light(const LightResources &lights, const PreparedLightSampler &sampler, const GeometryResources &scene,
             const LightSampleReference<Position, Normal, Error> &reference, UInt selection, Float index, Float u,
             Float v, Var<std::uint32_t> &invalid, const runes::Float *shutter = nullptr,
             const SpectralContext *spectral = nullptr, const UInt *receiver_links = nullptr) {
    DirectLightSample result;
    if (!lights.count) return result;
    if (spectral) result.source_support.emplace(false);
    const auto selected = sample_light_source(sampler, Float3{reference.position}, selection);
    const auto source = lights.references->read(selected.id);
    auto area = [&] {
        result.finite = true;
        const auto light = sample_area(lights.area, scene, source.y, u, v, shutter);
        const auto delta = light.position - Float3{reference.position};
        const auto distance_squared = dot3(delta, delta);
        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(distance_squared));
        $if (all(distance_squared > 0.f, isfinite(distance_squared))) {
            const auto wi = delta * (1.f / sqrt(distance_squared));
            const auto cosine = dot3(light.normal, -wi);
            $if (any(light.double_sided, cosine > 0.f)) {
                result.valid = true;
                result.wi = wi;
                if (spectral) {
                    *result.source_support = true;
                    result.radiance =
                        Float3{emission_spectrum(lights.area.spectra, source.y, light.radiance, *spectral)};
                } else
                    result.radiance = light.radiance;
                result.endpoint = light.hit;
                result.endpoint.t = sqrt(distance_squared);
                result.pdf = selected_light_pdf(
                    checked_light_area_pdf(light.pdf, distance_squared, absolute(cosine), invalid), selected.pmf);
                result.shadow =
                    area_shadow_ray(Float3{reference.position}, Float3{reference.ng}, light.position, light.normal, wi,
                                    Float3{reference.position_error}, light.position_error, light.traversal_error);
            };
        };
    };
    auto environment = [&] {
        const auto light = environment_sample(lights.environment, index, u, v);
        result.valid = true;
        result.wi = light.wi;
        if (spectral) {
            *result.source_support = maximum_component(light.radiance) > 0.f;
            result.radiance = Float3{reconstruct_illuminant(spectral->resources, light.radiance, spectral->wavelength)};
        } else
            result.radiance = light.radiance;
        result.pdf = selected_light_pdf(light.pdf, selected.pmf);
        result.shadow = Ray{offset_ray_origin(Float3{reference.position}, Float3{reference.ng}, light.wi,
                                              Float3{reference.position_error}),
                            light.wi, Float{0.f}, Float{ray_max}};
    };
    if (lights.area.count)
        $if (source.x == static_cast<std::uint32_t>(LightKind::Area)) {
            area();
        };
    if (lights.environment.enabled)
        $if (source.x == static_cast<std::uint32_t>(LightKind::Environment)) {
            environment();
        };
    if (lights.analytic_count)
        $if (source.x == static_cast<std::uint32_t>(LightKind::Analytic)) {
            const auto id = source.y;
            const auto p = lights.analytic_position->read(id), d = lights.analytic_direction->read(id);
            std::optional<Value<runes::uint2>> spectrum;
            const auto intensity = [&] {
                const auto value = lights.analytic_intensity->read(id);
                if (!spectral) return value;
                *result.source_support = true;
                if (lights.analytic_spectra.ranges.empty()) return value;
                spectrum.emplace(lights.analytic_spectra.ranges->read(id));
                const auto count = (*spectrum).y;
                Var sampled = value;
                $if (count != 0u) {
                    const auto power = evaluate_spectral_curve(lights.analytic_spectra.knots, (*spectrum).x, count,
                                                               spectral->wavelength);
                    sampled = pack(Float3{power}, value.w);
                };
                return def(sampled);
            }();
            const auto kind = p.w;
            result.pdf = discrete_pdf(selected.pmf);
            sample_analytic_light(
                kind, p, d, intensity, [&] { return Float3{reference.position}; },
                {result.valid, result.finite, result.wi, result.radiance},
                [&](Float distance2) {
                    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(distance2));
                },
                [&] {
                    result.shadow = Ray{offset_ray_origin(Float3{reference.position}, Float3{reference.ng}, result.wi,
                                                          Float3{reference.position_error}),
                                        result.wi, Float{0.f}, Float{ray_max}};
                },
                [&] {
                    const auto origin = offset_ray_origin(Float3{reference.position}, Float3{reference.ng}, result.wi,
                                                          Float3{reference.position_error});
                    const auto connection = xyz(p) - origin;
                    const auto distance = sqrt(dot3(connection, connection));
                    result.shadow = Ray{origin, connection * (1.f / distance), Float{0.f}, next_float_down(distance)};
                });
            if (spectral) {
                // Reconstruction is homogeneous in RGB. Applying it after the
                // distance/spot factor avoids overflow from unattenuated HDR intensity.
                const auto reconstruct = [&] {
                    result.radiance =
                        Float3{reconstruct_illuminant(spectral->resources, result.radiance, spectral->wavelength)};
                };
                if (spectrum)
                    $if ((*spectrum).y == 0u) {
                        reconstruct();
                    }; else
                        reconstruct();
            }
        };
    if (receiver_links && !lights.light_links.empty()) {
        const auto group = lights.light_links->read(selected.id);
        $if (all(group != 0u, (group & *receiver_links) == 0u)) {
            result.valid = false;
            result.radiance = runes::float3{};
            if (result.source_support) *result.source_support = false;
        };
    }
    return result;
}

inline DirectLightSample sample_light(const LightResources &lights, const PreparedLightSampler &sampler,
                                      const GeometryResources &scene, const Surface &surface, UInt selection,
                                      Float index, Float u, Float v, Var<std::uint32_t> &invalid,
                                      const runes::Float *shutter = nullptr, const SpectralContext *spectral = nullptr,
                                      const UInt *receiver_links = nullptr) {
    return sample_light(lights, sampler, scene, surface_light_reference(surface), selection, index, u, v, invalid,
                        shutter, spectral, receiver_links);
}

inline Float3 environment_radiance(const LightResources &lights, Float3 direction, const Bool &camera_ray,
                                   const SpectralContext *spectral = nullptr) {
    Var rgb = runes::float3{};
    if (lights.camera_environment.enabled) {
        $if (camera_ray) {
            rgb = environment_eval(lights.camera_environment, direction);
        } $else {
            rgb = environment_eval(lights.environment, direction);
        };
    } else {
        rgb = environment_eval(lights.environment, direction);
    }
    if (spectral) return Float3{reconstruct_illuminant(spectral->resources, rgb, spectral->wavelength)};
    return rgb;
}

inline DirectLightSample sample_volume_light(const LightResources &lights, const PreparedLightSampler &sampler,
                                             const GeometryResources &scene, Float3 position, UInt selection,
                                             Float index, Float u, Float v, Var<std::uint32_t> &invalid,
                                             const runes::Float *shutter = nullptr,
                                             const SpectralContext *spectral = nullptr) {
    const auto reference = volume_light_reference(position);
    const UInt links{0u}; // Surface link groups do not include volume receivers.
    return sample_light(lights, sampler, scene, reference, selection, index, u, v, invalid, shutter, spectral, &links);
}
inline Pdf environment_light_pdf(const LightResources &lights, const PreparedLightSampler &sampler, Float3 reference,
                                 Float3 direction) {
    if (!lights.environment.enabled) return solid_angle_pdf(Float{0.f});
    return selected_light_pdf(environment_pdf(lights.environment, direction),
                              light_source_pmf(sampler, UInt{lights.environment_id}, reference));
}
inline Float3 surface_radiance(const LightResources &lights, const GeometryResources &scene, const Hit &hit,
                               Float3 toward, const runes::Float *shutter = nullptr,
                               const SpectralContext *spectral = nullptr, const UInt *receiver_links = nullptr) {
    return area_emission(lights.area, scene, hit, toward, shutter, spectral, receiver_links);
}
inline Pdf surface_light_pdf(const LightResources &lights, const PreparedLightSampler &sampler,
                             const GeometryResources &scene, const Hit &hit, const Surface &surface, Float3 reference,
                             Float3 selection_reference, Var<std::uint32_t> &invalid) {
    PdfState result{solid_angle_pdf(Float{0.f})};
    if (!lights.area.count) return result;
    const auto triangle = area_id(lights.area, hit);
    const auto delta = surface.position - reference;
    const auto distance_squared = dot3(delta, delta);
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(distance_squared));
    $if (all(triangle != ~0u, distance_squared > 0.f, isfinite(distance_squared))) {
        const auto toward_reference = -delta * (1.f / sqrt(distance_squared));
        const auto conditional =
            checked_light_area_pdf(area_pdf(lights.area.inverse_area->read(triangle)), distance_squared,
                                   absolute(dot3(surface.ng, toward_reference)), invalid);
        result = selected_light_pdf(
            conditional, light_source_pmf(sampler, lights.triangle_lights->read(triangle), selection_reference));
    };
    return result;
}
inline Pdf surface_light_pdf(const LightResources &lights, const PreparedLightSampler &sampler,
                             const GeometryResources &scene, const Hit &hit, const Surface &surface, Float3 reference,
                             Var<std::uint32_t> &invalid) {
    return surface_light_pdf(lights, sampler, scene, hit, surface, reference, reference, invalid);
}

} // namespace sowilo::dsl
