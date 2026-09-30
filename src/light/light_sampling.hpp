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
    // Classification of the selected source, independent of receiver validity.
    Bool finite{false};
    Float3 wi = runes::float3{};
    Float3 radiance = runes::float3{};
    Pdf pdf = solid_angle_pdf(Float{0.f});
    Ray shadow{Float3{runes::float3{}}, Float3{runes::float3{}}, Float{0.f}, Float{0.f}};
    // Area endpoint for texture coverage; t is the unoffset world distance.
    Hit endpoint{Bool{false}, Float{0.f}, UInt{0u}, UInt{0u}, Float2{runes::float2{}}};
};

// A source and endpoint are selected before a receiver along a volume segment
// is known. Keep the selection PMF at that segment's reference point; facing,
// spot falloff and the area-to-solid-angle Jacobian depend on the later receiver.
struct FiniteLightEndpoint {
    Bool valid{false};
    UInt source_id{invalid_light_id};
    UInt source_kind{static_cast<std::uint32_t>(LightKind::Area)};
    Float source_pmf{0.f};
    Float3 position = runes::float3{};
    Float3 normal = runes::float3{};
    Float3 radiance = runes::float3{}; // Emission for area lights, intensity otherwise.
    Pdf conditional_area_pdf = area_pdf(Float{0.f});
    Bool double_sided{false};
    Float analytic_kind{float(AnalyticLightKind::Point)};
    Float3 spot_direction = runes::float3{};
    Float spot_inner_cos{0.f}, spot_outer_cos{0.f};
    Float3 position_error = runes::float3{};
    Float3 traversal_error = runes::float3{};
    Hit hit{Bool{false}, Float{0.f}, UInt{0u}, UInt{0u}, Float2{runes::float2{}}};
};

inline FiniteLightEndpoint sample_finite_light_endpoint(const GpuLightSet &lights, const GpuLightSampler &sampler,
                                                        const GpuScene &scene, V3 selection_reference, U selection, F u,
                                                        F v) {
    FiniteLightEndpoint result;
    if (!lights.count) return result;
    const auto selected = sample_light_source(sampler, selection_reference, selection);
    const auto source = lights.references->read(selected.id);
    result.source_id = selected.id;
    result.source_kind = extract<0>(source);
    result.source_pmf = selected.pmf;
    if (lights.area.count)
        if_(result.source_kind == static_cast<std::uint32_t>(LightKind::Area), [&] {
            const auto light = sample_area(lights.area, scene, extract<1>(source), u, v);
            result.valid = light.hit.hit;
            result.position = light.position;
            result.normal = light.normal;
            result.radiance = light.radiance;
            result.conditional_area_pdf = light.pdf;
            result.double_sided = light.double_sided;
            result.position_error = light.position_error;
            result.traversal_error = light.traversal_error;
            result.hit = light.hit;
        });
    if (lights.analytic_count)
        if_(result.source_kind == static_cast<std::uint32_t>(LightKind::Analytic), [&] {
            const auto id = extract<1>(source);
            const auto p = lights.analytic_position->read(id), d = lights.analytic_direction->read(id);
            const auto intensity = lights.analytic_intensity->read(id);
            result.analytic_kind = extract<3>(p);
            result.valid = result.analytic_kind != float(AnalyticLightKind::Directional);
            result.position = xyz(p);
            result.radiance = xyz(intensity);
            result.spot_direction = xyz(d);
            result.spot_inner_cos = extract<3>(intensity);
            result.spot_outer_cos = extract<3>(d);
        });
    // Environment and directional selections retain their original probability
    // mass and produce no finite endpoint. Do not retry or renormalize here.
    return result;
}

inline DirectLightSample evaluate_finite_endpoint(const Surface &receiver, const FiniteLightEndpoint &endpoint,
                                                  UInt &invalid) {
    DirectLightSample result;
    result.finite = endpoint.valid;
    if_(endpoint.valid, [&] {
        const auto delta = endpoint.position - receiver.position;
        const auto distance_squared = dot3(delta, delta);
        if_(!isfinite(distance_squared), [&] { invalid = failure_bit(NumericalFailure::PathArithmetic); });
        if_((distance_squared > 0.f) & isfinite(distance_squared), [&] {
            const auto distance = sqrt(distance_squared);
            result.wi = scale(delta, 1.f / distance);
            if_else(
                endpoint.source_kind == static_cast<std::uint32_t>(LightKind::Area),
                [&] {
                    const auto cosine = dot3(endpoint.normal, -result.wi);
                    if_(endpoint.double_sided | (cosine > 0.f), [&] {
                        result.valid = true;
                        result.radiance = endpoint.radiance;
                        result.endpoint = endpoint.hit;
                        result.endpoint.t = distance;
                        result.pdf =
                            selected_light_pdf(checked_light_area_pdf(endpoint.conditional_area_pdf, distance_squared,
                                                                      absolute(cosine), invalid),
                                               endpoint.source_pmf);
                        result.shadow = area_shadow_ray(receiver.position, receiver.ng, endpoint.position,
                                                        endpoint.normal, result.wi, receiver.position_error,
                                                        endpoint.position_error, endpoint.traversal_error);
                    });
                },
                [&] {
                    Float falloff = 1.f;
                    if_(endpoint.analytic_kind == float(AnalyticLightKind::Spot), [&] {
                        const auto cosine = dot3(-result.wi, endpoint.spot_direction);
                        if_else(
                            endpoint.spot_inner_cos == endpoint.spot_outer_cos,
                            [&] {
                                falloff = 0.f;
                                if_(cosine >= endpoint.spot_outer_cos, [&] { falloff = 1.f; });
                            },
                            [&] {
                                const auto t = clamp((cosine - endpoint.spot_outer_cos) /
                                                         (endpoint.spot_inner_cos - endpoint.spot_outer_cos),
                                                     0.f, 1.f);
                                falloff = t * t * t * t;
                            });
                    });
                    result.valid = falloff > 0.f;
                    result.pdf = discrete_pdf(endpoint.source_pmf);
                    result.radiance = scale(endpoint.radiance, falloff / distance_squared);
                    const auto origin =
                        offset_ray_origin(receiver.position, receiver.ng, result.wi, receiver.position_error);
                    const auto connection = endpoint.position - origin;
                    const auto shadow_distance = sqrt(dot3(connection, connection));
                    result.shadow = Ray{origin, scale(connection, 1.f / shadow_distance), Float{0.f},
                                        next_float_down(shadow_distance)};
                });
        });
    });
    return result;
}

inline DirectLightSample evaluate_finite_endpoint(V3 receiver, const FiniteLightEndpoint &endpoint, UInt &invalid) {
    const Surface reference{Float3{receiver},
                            Float3{runes::float3{}},
                            Float3{runes::float3{}},
                            Float3{runes::float3{}},
                            Float2{runes::float2{}},
                            Float{0.f},
                            Float{0.f}};
    return evaluate_finite_endpoint(reference, endpoint, invalid);
}

inline DirectLightSample sample_light(const GpuLightSet &lights, const GpuLightSampler &sampler, const GpuScene &scene,
                                      const Surface &reference, U selection, F index, F u, F v, UInt &invalid) {
    DirectLightSample result;
    if (!lights.count) return result;
    const auto selected = sample_light_source(sampler, reference.position, selection);
    const auto source = lights.references->read(selected.id);
    auto area = [&] {
        result.finite = true;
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
                    result.finite = true;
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
                             const Hit &hit, const Surface &surface, V3 reference, V3 selection_reference,
                             UInt &invalid) {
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
        result = selected_light_pdf(
            conditional, light_source_pmf(sampler, lights.triangle_lights->read(triangle), selection_reference));
    });
    return result;
}
inline Pdf surface_light_pdf(const GpuLightSet &lights, const GpuLightSampler &sampler, const GpuScene &scene,
                             const Hit &hit, const Surface &surface, V3 reference, UInt &invalid) {
    return surface_light_pdf(lights, sampler, scene, hit, surface, reference, reference, invalid);
}

} // namespace sowilo::gpu
