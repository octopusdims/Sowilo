#pragma once
#include "core/numerical_diagnostics.hpp"
#include "surface/scattering.hpp"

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

// A source and endpoint are selected before a receiver along a volume segment
// is known. Keep the selection PMF at that segment's reference point; facing,
// spot falloff and the area-to-solid-angle Jacobian depend on the later receiver.
struct FiniteLightEndpoint {
    Var<bool> valid{false};
    Var<std::uint32_t> source_id{invalid_light_id};
    Var<std::uint32_t> source_kind{static_cast<std::uint32_t>(LightKind::Area)};
    Var<float> source_pmf{0.f};
    Var<runes::float3> position = runes::float3{};
    Var<runes::float3> normal = runes::float3{};
    Var<runes::float3> radiance = runes::float3{}; // Emission for area lights, intensity otherwise.
    PdfState conditional_area_pdf = area_pdf(Float{0.f});
    Var<bool> double_sided{false};
    Var<float> analytic_kind{float(AnalyticLightKind::Point)};
    Var<runes::float3> spot_direction = runes::float3{};
    Var<float> spot_inner_cos{0.f}, spot_outer_cos{0.f};
    Var<runes::float3> position_error = runes::float3{};
    Var<runes::float3> traversal_error = runes::float3{};
    HitState hit{Bool{false}, Float{0.f}, UInt{0u}, UInt{0u}, Float2{runes::float2{}}};
    void store(const FiniteLightEndpoint &other) {
        valid.store(other.valid.load());
        source_id.store(other.source_id.load());
        source_kind.store(other.source_kind.load());
        source_pmf.store(other.source_pmf.load());
        position.store(other.position.load());
        normal.store(other.normal.load());
        radiance.store(other.radiance.load());
        conditional_area_pdf.store(other.conditional_area_pdf.load());
        double_sided.store(other.double_sided.load());
        analytic_kind.store(other.analytic_kind.load());
        spot_direction.store(other.spot_direction.load());
        spot_inner_cos.store(other.spot_inner_cos.load());
        spot_outer_cos.store(other.spot_outer_cos.load());
        position_error.store(other.position_error.load());
        traversal_error.store(other.traversal_error.load());
        hit.store(other.hit.load());
    }
};

inline FiniteLightEndpoint sample_finite_light_endpoint(const GpuLightSet &lights, const GpuLightSampler &sampler,
                                                        const GpuScene &scene, V3 selection_reference, U selection, F u,
                                                        F v, const runes::Float *shutter = nullptr) {
    FiniteLightEndpoint result;
    if (!lights.count) return result;
    const auto selected = sample_light_source(sampler, selection_reference, selection);
    const auto source = lights.references->read(selected.id);
    result.source_id.store(selected.id);
    result.source_kind.store(extract<0>(source));
    result.source_pmf.store(selected.pmf);
    if (lights.area.count)
        if_(result.source_kind.load() == static_cast<std::uint32_t>(LightKind::Area), [&] {
            const auto light = sample_area(lights.area, scene, extract<1>(source), u, v, shutter);
            result.valid.store(light.hit.hit.load());
            result.position.store(light.position.load());
            result.normal.store(light.normal.load());
            result.radiance.store(light.radiance.load());
            result.conditional_area_pdf.store(light.pdf.load());
            result.double_sided.store(light.double_sided.load());
            result.position_error.store(light.position_error.load());
            result.traversal_error.store(light.traversal_error.load());
            result.hit.store(light.hit.load());
        });
    if (lights.analytic_count)
        if_(result.source_kind.load() == static_cast<std::uint32_t>(LightKind::Analytic), [&] {
            const auto id = extract<1>(source);
            const auto p = lights.analytic_position->read(id), d = lights.analytic_direction->read(id);
            const auto intensity = lights.analytic_intensity->read(id);
            result.analytic_kind.store(extract<3>(p));
            result.valid.store(result.analytic_kind.load() != float(AnalyticLightKind::Directional));
            result.position.store(xyz(p));
            result.radiance.store(xyz(intensity));
            result.spot_direction.store(xyz(d));
            result.spot_inner_cos.store(extract<3>(intensity));
            result.spot_outer_cos.store(extract<3>(d));
        });
    // Environment and directional selections retain their original probability
    // mass and produce no finite endpoint. Do not retry or renormalize here.
    return result;
}

inline DirectLightSample evaluate_finite_endpoint(const Surface &receiver, const FiniteLightEndpoint &endpoint,
                                                  Var<std::uint32_t> &invalid) {
    DirectLightSample result;
    result.finite.store(endpoint.valid.load());
    if_(endpoint.valid.load(), [&] {
        const auto delta = endpoint.position.load() - receiver.position.load();
        const auto distance_squared = dot3(delta, delta);
        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(distance_squared));
        if_((distance_squared > 0.f) & isfinite(distance_squared), [&] {
            const auto distance = sqrt(distance_squared);
            result.wi.store(scale(delta, 1.f / distance));
            if_else(
                endpoint.source_kind.load() == static_cast<std::uint32_t>(LightKind::Area),
                [&] {
                    const auto cosine = dot3(endpoint.normal.load(), -result.wi.load());
                    if_(endpoint.double_sided.load() | (cosine > 0.f), [&] {
                        result.valid.store(true);
                        result.radiance.store(endpoint.radiance.load());
                        result.endpoint.store(endpoint.hit.load());
                        result.endpoint.t.store(distance);
                        result.pdf.store(
                            selected_light_pdf(checked_light_area_pdf(endpoint.conditional_area_pdf.load(),
                                                                      distance_squared, absolute(cosine), invalid),
                                               endpoint.source_pmf.load()));
                        result.shadow.store(
                            area_shadow_ray(receiver.position.load(), receiver.ng.load(), endpoint.position.load(),
                                            endpoint.normal.load(), result.wi.load(), receiver.position_error.load(),
                                            endpoint.position_error.load(), endpoint.traversal_error.load()));
                    });
                },
                [&] {
                    Var<float> falloff = 1.f;
                    if_(endpoint.analytic_kind.load() == float(AnalyticLightKind::Spot), [&] {
                        const auto cosine = dot3(-result.wi.load(), endpoint.spot_direction.load());
                        if_else(
                            endpoint.spot_inner_cos.load() == endpoint.spot_outer_cos.load(),
                            [&] {
                                falloff.store(0.f);
                                if_(cosine >= endpoint.spot_outer_cos.load(), [&] { falloff.store(1.f); });
                            },
                            [&] {
                                const auto t =
                                    clamp((cosine - endpoint.spot_outer_cos.load()) /
                                              (endpoint.spot_inner_cos.load() - endpoint.spot_outer_cos.load()),
                                          0.f, 1.f);
                                falloff.store(t * t * t * t);
                            });
                    });
                    result.valid.store(falloff.load() > 0.f);
                    result.pdf.store(discrete_pdf(endpoint.source_pmf.load()));
                    result.radiance.store(scale(endpoint.radiance.load(), falloff.load() / distance_squared));
                    const auto origin = offset_ray_origin(receiver.position.load(), receiver.ng.load(),
                                                          result.wi.load(), receiver.position_error.load());
                    const auto connection = endpoint.position.load() - origin;
                    const auto shadow_distance = sqrt(dot3(connection, connection));
                    result.shadow.store(Ray{origin, scale(connection, 1.f / shadow_distance), Float{0.f},
                                            next_float_down(shadow_distance)});
                });
        });
    });
    return result;
}

inline DirectLightSample evaluate_finite_endpoint(V3 receiver, const FiniteLightEndpoint &endpoint,
                                                  Var<std::uint32_t> &invalid) {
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
                                      const Surface &reference, U selection, F index, F u, F v,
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

inline Float3 environment_radiance(const GpuLightSet &lights, V3 direction) {
    return environment_eval(lights.environment, direction);
}

inline DirectLightSample sample_volume_light(const GpuLightSet &lights, const GpuLightSampler &sampler,
                                             const GpuScene &scene, V3 position, U selection, F index, F u, F v,
                                             Var<std::uint32_t> &invalid, const runes::Float *shutter = nullptr) {
    // A volume vertex has no surface normal or surface-origin error. Zero normals
    // leave its origin exact while retaining the area emitter's endpoint offset.
    const Surface reference{Float3{position},
                            Float3{runes::float3{}},
                            Float3{runes::float3{}},
                            Float3{runes::float3{}},
                            Float2{runes::float2{}},
                            Float{0.f},
                            Float{0.f}};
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
