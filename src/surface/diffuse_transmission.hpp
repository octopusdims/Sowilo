#pragma once
#include "core/shader.hpp"
#include "surface/scattering.hpp"
#include "core/warp.hpp"

namespace sowilo::dsl {
inline Float diffuse_reflection_probability(const BsdfParameters &m) {
    const auto r = maximum_component(m.color), t = maximum_component(m.transmittance);
    Var probability = 0.f;
    $if (r + t > 0.f) {
        probability = r / (r + t);
    };
    return probability;
}
inline Evaluation evaluate_diffuse_transmission(const BsdfParameters &m, const Surface &surface, Float3 wi,
                                                TransportMode mode = TransportMode::Radiance) {
    const auto frame = shading_frame(surface);
    const auto co = dot(surface.wo, frame.normal), ci = dot(wi, frame.normal);
    const auto pr = diffuse_reflection_probability(m);
    Var f = runes::float3{};
    Var pdf = 0.f;
    $if (all(co > 0.f, maximum_component(m.color) + maximum_component(m.transmittance) > 0.f)) {
        $if (all(ci > 0.f, reflection_hemisphere(surface, wi))) {
            f = m.color * (shading_correction(surface, wi, mode) / pi);
            pdf = pr * ci / pi;
        };
        $if (all(ci < 0.f, transmission_hemisphere(surface, wi))) {
            f = m.transmittance * (shading_correction(surface, wi, mode) / pi);
            pdf = (1.f - pr) * -ci / pi;
        };
    };
    return {f, solid_angle_pdf(pdf)};
}
inline Scatter sample_diffuse_transmission(const BsdfParameters &m, const Surface &surface, Float component, Float u,
                                           Float v, TransportMode mode = TransportMode::Radiance) {
    Var result = null_scatter();
    $if (maximum_component(m.color) + maximum_component(m.transmittance) > 0.f) {
        const auto reflection = component < diffuse_reflection_probability(m);
        Var local = cosine_hemisphere(u, v);
        $if (!reflection) {
            local.z = -local.z;
        };
        const auto wi = normalize_safe(shading_frame(surface).world(local), 1e-30f);
        const auto evaluation = evaluate_diffuse_transmission(m, surface, wi, mode);
        result = continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection);
        $if (all(!reflection, result.pdf.value > 0.f)) {
            result.flags = static_cast<unsigned>(ScatterFlags::Transmission);
        };
    };
    return result;
}
} // namespace sowilo::dsl
