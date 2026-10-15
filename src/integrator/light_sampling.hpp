#pragma once
#include "core/numerical_diagnostics.hpp"
#include "surface/scattering.hpp"
#include "light/light_sample_reference.hpp"

#include "light/light_set.hpp"
#include "sampler/light_selection.hpp"
#include "light/area_sampling.hpp"
#include "light/environment_sampling.hpp"

namespace sowilo::gpu {

// The light layer combines discrete light selection and conditional direction
// sampling. Extended lights use solid-angle PDFs; analytic lights use discrete
// probabilities, retaining their incompatible measure through MIS.
inline Pdf selected_light_pdf(const Pdf &conditional, F pmf) {
    Var<float> density = 0.f;
    if_(has_measure(conditional, PdfMeasure::SolidAngle), [&] { density.store(conditional.value * pmf); });
    return solid_angle_pdf(density.load());
}
inline Pdf selected_light_pdf(const Pdf &conditional, float pmf) { return selected_light_pdf(conditional, Float{pmf}); }

inline Pdf checked_light_area_pdf(const Pdf &area, F distance_squared, F cosine, Var<std::uint32_t> &invalid) {
    Var<float> density = 0.f;
    if_(has_measure(area, PdfMeasure::Area) & (distance_squared > 0.f) & isfinite(distance_squared) & (cosine > 0.f) &
            isfinite(cosine),
        [&] {
            density.store(area.value * distance_squared / cosine);
            SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(density.load()));
        });
    return solid_angle_pdf(density.load());
}

struct DirectLightSample {
    Var<bool> valid{false};
    // Classification of the selected source, independent of receiver validity.
    Var<bool> finite{false};
    Var<runes::float3> wi = runes::float3{};
    Var<runes::float3> radiance = runes::float3{};
    PdfState pdf = solid_angle_pdf(Float{0.f});
    RayState shadow{Float3{runes::float3{}}, Float3{runes::float3{}}, Float{0.f}, Float{0.f}};
    // Area endpoint for texture coverage; t is the unoffset world distance.
    HitState endpoint{Bool{false}, Float{0.f}, UInt{0u}, UInt{0u}, Float2{runes::float2{}}};
};

template<class Position, class Normal, class Error>
inline DirectLightSample sample_light(const GpuLightSet &lights, const GpuLightSampler &sampler, const GpuScene &scene,
                                      const LightSampleReference<Position, Normal, Error> &reference, U selection, F index, F u, F v,
                                      Var<std::uint32_t> &invalid, const runes::Float *shutter = nullptr) {
    DirectLightSample result;
    if (!lights.count) return result;
    const auto selected = sample_light_source(sampler, reference.position.load(), selection);
    const auto source = lights.references->read(selected.id);
    auto area = [&] {
        result.finite.store(true);
        const auto light = sample_area(lights.area, scene, extract<1>(source), u, v, shutter);
        const auto delta = light.position.load() - reference.position.load();
        const auto distance_squared = dot3(delta, delta);
        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(distance_squared));
        if_((distance_squared > 0.f) & isfinite(distance_squared), [&] {
            const auto wi = scale(delta, 1.f / sqrt(distance_squared));
            const auto cosine = dot3(light.normal.load(), -wi);
            if_(light.double_sided.load() | (cosine > 0.f), [&] {
                result.valid.store(true);
                result.wi.store(wi);
                result.radiance.store(light.radiance.load());
                result.endpoint.store(light.hit.load());
                result.endpoint.t.store(sqrt(distance_squared));
                result.pdf.store(selected_light_pdf(
                    checked_light_area_pdf(light.pdf.load(), distance_squared, absolute(cosine), invalid),
                    selected.pmf));
                result.shadow.store(area_shadow_ray(
                    reference.position.load(), reference.ng.load(), light.position.load(), light.normal.load(), wi,
                    reference.position_error.load(), light.position_error.load(), light.traversal_error.load()));
            });
        });
    };
    auto environment = [&] {
        const auto light = environment_sample(lights.environment, index, u, v);
        result.valid.store(true);
        result.wi.store(light.wi);
        result.radiance.store(light.radiance);
        result.pdf.store(selected_light_pdf(light.pdf, selected.pmf));
        result.shadow.store(Ray{offset_ray_origin(reference.position.load(), reference.ng.load(), light.wi,
                                                  reference.position_error.load()),
                                light.wi, Float{0.f}, Float{ray_max}});
    };
    if (lights.area.count) if_(extract<0>(source) == static_cast<std::uint32_t>(LightKind::Area), area);
    if (lights.environment.enabled)
        if_(extract<0>(source) == static_cast<std::uint32_t>(LightKind::Environment), environment);
    if (lights.analytic_count)
        if_(extract<0>(source) == static_cast<std::uint32_t>(LightKind::Analytic), [&] {
            const auto id = extract<1>(source);
            const auto p = lights.analytic_position->read(id), d = lights.analytic_direction->read(id);
            const auto intensity = lights.analytic_intensity->read(id);
            const auto kind = extract<3>(p);
            result.pdf.store(discrete_pdf(selected.pmf));
            if_else(
                kind == float(AnalyticLightKind::Directional),
                [&] {
                    result.valid.store(true);
                    result.wi.store(-xyz(d));
                    result.radiance.store(xyz(intensity));
                    result.shadow.store(Ray{offset_ray_origin(reference.position.load(), reference.ng.load(),
                                                              result.wi.load(), reference.position_error.load()),
                                            result.wi.load(), Float{0.f}, Float{ray_max}});
                },
                [&] {
                    result.finite.store(true);
                    const auto delta = xyz(p) - reference.position.load();
                    const auto distance2 = dot3(delta, delta);
                    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(distance2));
                    if_((distance2 > 0.f) & isfinite(distance2), [&] {
                        result.wi.store(scale(delta, 1.f / sqrt(distance2)));
                        Var<float> falloff = 1.f;
                        if_(kind == float(AnalyticLightKind::Spot), [&] {
                            const auto cosine = dot3(-result.wi.load(), xyz(d));
                            if_else(
                                extract<3>(intensity) == extract<3>(d),
                                [&] {
                                    falloff.store(0.f);
                                    if_(cosine >= extract<3>(d), [&] { falloff.store(1.f); });
                                },
                                [&] {
                                    const auto t = clamp(
                                        (cosine - extract<3>(d)) / (extract<3>(intensity) - extract<3>(d)), 0.f, 1.f);
                                    falloff.store(t * t * t * t);
                                });
                        });
                        result.valid.store(falloff.load() > 0.f);
                        result.radiance.store(scale(xyz(intensity), falloff.load() / distance2));
                        const auto origin = offset_ray_origin(reference.position.load(), reference.ng.load(),
                                                              result.wi.load(), reference.position_error.load());
                        const auto connection = xyz(p) - origin;
                        const auto distance = sqrt(dot3(connection, connection));
                        result.shadow.store(
                            Ray{origin, scale(connection, 1.f / distance), Float{0.f}, next_float_down(distance)});
                    });
                });
        });
    return result;
}

inline DirectLightSample sample_light(const GpuLightSet &lights, const GpuLightSampler &sampler, const GpuScene &scene,
                                      const Surface &surface, U selection, F index, F u, F v,
                                      Var<std::uint32_t> &invalid, const runes::Float *shutter = nullptr) {
    return sample_light(lights, sampler, scene, surface_light_reference(surface), selection, index, u, v, invalid, shutter);
}

inline Float3 environment_radiance(const GpuLightSet &lights, V3 direction) {
    return environment_eval(lights.environment, direction);
}

inline DirectLightSample sample_volume_light(const GpuLightSet &lights, const GpuLightSampler &sampler,
                                             const GpuScene &scene, V3 position, U selection, F index, F u, F v,
                                             Var<std::uint32_t> &invalid, const runes::Float *shutter = nullptr) {
    const auto reference = volume_light_reference(position);
    return sample_light(lights, sampler, scene, reference, selection, index, u, v, invalid, shutter);
}
inline Pdf environment_light_pdf(const GpuLightSet &lights, const GpuLightSampler &sampler, V3 reference,
                                 V3 direction) {
    if (!lights.environment.enabled) return solid_angle_pdf(Float{0.f});
    return selected_light_pdf(environment_pdf(lights.environment, direction),
                              light_source_pmf(sampler, UInt{lights.environment_id}, reference));
}
inline Float3 surface_radiance(const GpuLightSet &lights, const GpuScene &scene, const Hit &hit, V3 toward,
                               const runes::Float *shutter = nullptr) {
    return area_emission(lights.area, scene, hit, toward, shutter);
}
inline Pdf surface_light_pdf(const GpuLightSet &lights, const GpuLightSampler &sampler, const GpuScene &scene,
                             const Hit &hit, const Surface &surface, V3 reference, V3 selection_reference,
                             Var<std::uint32_t> &invalid) {
    PdfState result{solid_angle_pdf(Float{0.f})};
    if (!lights.area.count) return result.load();
    const auto triangle = area_id(lights.area, hit);
    const auto delta = surface.position.load() - reference;
    const auto distance_squared = dot3(delta, delta);
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(distance_squared));
    if_((triangle != ~0u) & (distance_squared > 0.f) & isfinite(distance_squared), [&] {
        const auto toward_reference = scale(-delta, 1.f / sqrt(distance_squared));
        const auto conditional =
            checked_light_area_pdf(area_pdf(lights.area.inverse_area->read(triangle)), distance_squared,
                                   absolute(dot3(surface.ng.load(), toward_reference)), invalid);
        result.store(selected_light_pdf(
            conditional, light_source_pmf(sampler, lights.triangle_lights->read(triangle), selection_reference)));
    });
    return result.load();
}
inline Pdf surface_light_pdf(const GpuLightSet &lights, const GpuLightSampler &sampler, const GpuScene &scene,
                             const Hit &hit, const Surface &surface, V3 reference, Var<std::uint32_t> &invalid) {
    return surface_light_pdf(lights, sampler, scene, hit, surface, reference, reference, invalid);
}

} // namespace sowilo::gpu
