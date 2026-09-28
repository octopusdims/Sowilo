#pragma once
#include "core/numerical_status.hpp"

#include "light/light_set.hpp"
#include "light/source_sampling.hpp"
#include "light/area_sampling.hpp"
#include "light/environment_sampling.hpp"

namespace sowilo::gpu {

// The light layer combines discrete light selection and conditional direction
// sampling. Extended lights use solid-angle PDFs; analytic lights use discrete
// probabilities, retaining their incompatible measure through MIS.
inline Pdf selected_light_pdf(const Pdf &conditional, F pmf) {
    Float density = 0.f;
    if_(has_measure(conditional, PdfMeasure::SolidAngle), [&] { density = conditional.value * pmf; });
    return solid_angle_pdf(density);
}
inline Pdf selected_light_pdf(const Pdf &conditional, float pmf) { return selected_light_pdf(conditional, Float{pmf}); }

inline Pdf checked_light_area_pdf(const Pdf &area, F distance_squared, F cosine, UInt &invalid) {
    Float density = 0.f;
    if_(has_measure(area, PdfMeasure::Area) & (distance_squared > 0.f) & isfinite(distance_squared) & (cosine > 0.f) &
            isfinite(cosine),
        [&] {
            density = area.value * distance_squared / cosine;
            if_(!isfinite(density), [&] { invalid = failure_bit(NumericalFailure::PathArithmetic); });
        });
    return solid_angle_pdf(density);
}

struct DirectLightSample {
    Bool valid{false};
    Float3 wi = runes::float3{};
    Float3 radiance = runes::float3{};
    Pdf pdf = solid_angle_pdf(Float{0.f});
    Ray shadow{Float3{runes::float3{}}, Float3{runes::float3{}}, Float{0.f}, Float{0.f}};
    // Area endpoint for texture coverage; t is the unoffset world distance.
    Hit endpoint{Bool{false}, Float{0.f}, UInt{0u}, UInt{0u}, Float2{runes::float2{}}};
};

inline DirectLightSample sample_light(const GpuLightSet &lights, const GpuLightSampler &sampler, const GpuScene &scene,
                                      const Surface &reference, U selection, F index, F u, F v, UInt &invalid) {
    DirectLightSample result;
    if (!lights.count) return result;
    const auto selected = sample_light_source(sampler, reference.position, selection);
    const auto source = lights.references->read(selected.id);
    auto area = [&] {
        const auto light = sample_area(lights.area, scene, extract<1>(source), u, v);
        const auto delta = light.position - reference.position;
        const auto distance_squared = dot3(delta, delta);
        if_(!isfinite(distance_squared), [&] { invalid = failure_bit(NumericalFailure::PathArithmetic); });
        if_((distance_squared > 0.f) & isfinite(distance_squared), [&] {
            const auto wi = scale(delta, 1.f / sqrt(distance_squared));
            const auto cosine = dot3(light.normal, -wi);
            if_(light.double_sided | (cosine > 0.f), [&] {
                result.valid = true;
                result.wi = wi;
                result.radiance = light.radiance;
                result.endpoint = light.hit;
                result.endpoint.t = sqrt(distance_squared);
                result.pdf = selected_light_pdf(
                    checked_light_area_pdf(light.pdf, distance_squared, absolute(cosine), invalid), selected.pmf);
                result.shadow = area_shadow_ray(reference.position, reference.ng, light.position, light.normal, wi,
                                                reference.position_error, light.position_error, light.traversal_error);
            });
        });
    };
    auto environment = [&] {
        const auto light = environment_sample(lights.environment, index, u, v);
        result.valid = true;
        result.wi = light.wi;
        result.radiance = light.radiance;
        result.pdf = selected_light_pdf(light.pdf, selected.pmf);
        result.shadow = Ray{offset_ray_origin(reference.position, reference.ng, light.wi, reference.position_error),
                            light.wi, Float{0.f}, Float{ray_max}};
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
            result.pdf = discrete_pdf(selected.pmf);
            if_else(
                kind == float(AnalyticLightKind::Directional),
                [&] {
                    result.valid = true;
                    result.wi = -xyz(d);
                    result.radiance = xyz(intensity);
                    result.shadow =
                        Ray{offset_ray_origin(reference.position, reference.ng, result.wi, reference.position_error),
                            result.wi, Float{0.f}, Float{ray_max}};
                },
                [&] {
                    const auto delta = xyz(p) - reference.position;
                    const auto distance2 = dot3(delta, delta);
                    if_(!isfinite(distance2), [&] { invalid = failure_bit(NumericalFailure::PathArithmetic); });
                    if_((distance2 > 0.f) & isfinite(distance2), [&] {
                        result.wi = scale(delta, 1.f / sqrt(distance2));
                        Float falloff = 1.f;
                        if_(kind == float(AnalyticLightKind::Spot), [&] {
                            const auto cosine = dot3(-result.wi, xyz(d));
                            if_else(
                                extract<3>(intensity) == extract<3>(d),
                                [&] {
                                    falloff = 0.f;
                                    if_(cosine >= extract<3>(d), [&] { falloff = 1.f; });
                                },
                                [&] {
                                    const auto t = clamp(
                                        (cosine - extract<3>(d)) / (extract<3>(intensity) - extract<3>(d)), 0.f, 1.f);
                                    falloff = t * t * t * t;
                                });
                        });
                        result.valid = falloff > 0.f;
                        result.radiance = scale(xyz(intensity), falloff / distance2);
                        const auto origin =
                            offset_ray_origin(reference.position, reference.ng, result.wi, reference.position_error);
                        const auto connection = xyz(p) - origin;
                        const auto distance = sqrt(dot3(connection, connection));
                        result.shadow =
                            Ray{origin, scale(connection, 1.f / distance), Float{0.f}, next_float_down(distance)};
                    });
                });
        });
    return result;
}

inline Float3 environment_radiance(const GpuLightSet &lights, V3 direction) {
    return environment_eval(lights.environment, direction);
}

inline DirectLightSample sample_volume_light(const GpuLightSet &lights, const GpuLightSampler &sampler,
                                             const GpuScene &scene, V3 position, U selection, F index, F u, F v,
                                             UInt &invalid) {
    // A volume vertex has no surface normal or surface-origin error. Zero normals
    // leave its origin exact while retaining the area emitter's endpoint offset.
    const Surface reference{Float3{position},
                            Float3{runes::float3{}},
                            Float3{runes::float3{}},
                            Float3{runes::float3{}},
                            Float2{runes::float2{}},
                            Float{0.f},
                            Float{0.f}};
    return sample_light(lights, sampler, scene, reference, selection, index, u, v, invalid);
}
inline Pdf environment_light_pdf(const GpuLightSet &lights, const GpuLightSampler &sampler, V3 reference,
                                 V3 direction) {
    if (!lights.environment.enabled) return solid_angle_pdf(Float{0.f});
    return selected_light_pdf(environment_pdf(lights.environment, direction),
                              light_source_pmf(sampler, UInt{lights.environment_id}, reference));
}
inline Float3 surface_radiance(const GpuLightSet &lights, const GpuScene &scene, const Hit &hit, V3 toward) {
    return area_emission(lights.area, scene, hit, toward);
}
inline Pdf surface_light_pdf(const GpuLightSet &lights, const GpuLightSampler &sampler, const GpuScene &scene,
                             const Hit &hit, const Surface &surface, V3 reference, UInt &invalid) {
    Pdf result = solid_angle_pdf(Float{0.f});
    if (!lights.area.count) return result;
    const auto triangle = area_id(lights.area, hit);
    const auto delta = surface.position - reference;
    const auto distance_squared = dot3(delta, delta);
    if_(!isfinite(distance_squared), [&] { invalid = failure_bit(NumericalFailure::PathArithmetic); });
    if_((triangle != ~0u) & (distance_squared > 0.f) & isfinite(distance_squared), [&] {
        const auto toward_reference = scale(-delta, 1.f / sqrt(distance_squared));
        const auto conditional =
            checked_light_area_pdf(area_pdf(lights.area.inverse_area->read(triangle)), distance_squared,
                                   absolute(dot3(surface.ng, toward_reference)), invalid);
        result = selected_light_pdf(conditional,
                                    light_source_pmf(sampler, lights.triangle_lights->read(triangle), reference));
    });
    return result;
}

} // namespace sowilo::gpu
