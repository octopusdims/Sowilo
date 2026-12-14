#pragma once
#include "integrator/light_sampling.hpp"

namespace sowilo::dsl::reference {
// Retained solely as a deferred-endpoint test oracle; production samples at its receiver.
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

inline FiniteLightEndpoint sample_finite_light_endpoint(const LightResources &lights,
                                                        const PreparedLightSampler &sampler,
                                                        const GeometryResources &scene, Float3 selection_reference,
                                                        UInt selection, Float u, Float v, const runes::Float *shutter = nullptr) {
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
            result.position.store(p.xyz());
            result.radiance.store(intensity.xyz());
            result.spot_direction.store(d.xyz());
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
        const auto delta = endpoint.position.load() - receiver.position;
        const auto distance_squared = dot(delta, delta);
        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::PathArithmetic, !isfinite(distance_squared));
        if_((distance_squared > 0.f) & isfinite(distance_squared), [&] {
            const auto distance = sqrt(distance_squared);
            result.wi.store(scale(delta, 1.f / distance));
            if_else(
                endpoint.source_kind.load() == static_cast<std::uint32_t>(LightKind::Area),
                [&] {
                    const auto cosine = dot(endpoint.normal.load(), -result.wi.load());
                    if_(endpoint.double_sided.load() | (cosine > 0.f), [&] {
                        result.valid.store(true);
                        result.radiance.store(endpoint.radiance.load());
                        result.endpoint.store(endpoint.hit.load());
                        result.endpoint.t.store(distance);
                        result.pdf.store(
                            selected_light_pdf(checked_light_area_pdf(endpoint.conditional_area_pdf.load(),
                                                                      distance_squared, abs_preserve_negative_zero(cosine), invalid),
                                               endpoint.source_pmf.load()));
                        result.shadow.store(area_shadow_ray(receiver.position, receiver.ng, endpoint.position.load(),
                                                            endpoint.normal.load(), result.wi.load(),
                                                            receiver.position_error, endpoint.position_error.load(),
                                                            endpoint.traversal_error.load()));
                    });
                },
                [&] {
                    Var<float> falloff = 1.f;
                    if_(endpoint.analytic_kind.load() == float(AnalyticLightKind::Spot), [&] {
                        const auto cosine = dot(-result.wi.load(), endpoint.spot_direction.load());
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
                    const auto origin =
                        offset_ray_origin(receiver.position, receiver.ng, result.wi.load(), receiver.position_error);
                    const auto connection = endpoint.position.load() - origin;
                    const auto shadow_distance = sqrt(dot(connection, connection));
                    result.shadow.store(Ray{origin, scale(connection, 1.f / shadow_distance), Float{0.f},
                                            next_float_down(shadow_distance)});
                });
        });
    });
    return result;
}

inline DirectLightSample evaluate_finite_endpoint(Float3 receiver, const FiniteLightEndpoint &endpoint,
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

} // namespace sowilo::dsl::reference
