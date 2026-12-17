#pragma once
#include "core/shader.hpp"

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"

namespace sowilo::dsl {

inline Evaluation evaluate_conductor(const BsdfParameters &m, const Surface &surface, Float3 wi,
                                     TransportMode mode = TransportMode::Radiance) {
    Var f = runes::float3{};
    Var pdf = 0.f;
    const auto frame = microfacet_frame(surface, m);
    const auto wo_l = frame.local(surface.wo);
    const auto wi_l = frame.local(wi);
    const auto co = wo_l.z;
    const auto ci = wi_l.z;
    $if (all(m.alpha > 0.f, co > 1e-8f, ci > 1e-8f, reflection_hemisphere(surface, wi))) {
        const auto wm = normalize_safe(wo_l + wi_l, 1e-30f);
        const auto fresnel = conductor_fresnel(clamp(dot(wo_l, wm), 0.f, 1.f), m.color, m.absorption);
        const auto d = ggx_D(wm, m.alpha, alpha_y(m));
        const auto lambda_o = ggx_lambda(wo_l, m.alpha, alpha_y(m));
        const auto g = 1.f / (1.f + lambda_o + ggx_lambda(wi_l, m.alpha, alpha_y(m)));
        f = fresnel * (d * g / (4.f * co * ci) * shading_correction(surface, wi, mode));
        // VNDF normal density D(wm) G1(wo) |wo.wm| / cos(wo), followed by
        // the reflection Jacobian 1 / (4 |wo.wm|). Rejected proposals retain
        // their probability mass: this density is not hemisphere-normalized.
        pdf = d / (4.f * co * (1.f + lambda_o));
    };
    return {f, solid_angle_pdf(pdf)};
}

inline Scatter sample_smooth_conductor(const BsdfParameters &m, const Surface &surface,
                                       TransportMode mode = TransportMode::Radiance) {
    Var result = null_scatter();
    Var n = surface.ns;
    $if (dot(n, surface.wo) < 0.f) {
        n = -n;
    };
    const auto cos_i = clamp(dot(surface.wo, n), 0.f, 1.f);
    $if (cos_i > 0.f) {
        const auto wi = normalize_safe(n * (2.f * cos_i) - surface.wo, 1e-30f);
        $if (reflection_hemisphere(surface, wi)) {
            result = specular_scatter(surface, wi, conductor_fresnel(cos_i, m.color, m.absorption), 1.f,
                                      ScatterFlags::Reflection, mode);
        };
    };
    return result;
}

inline Scatter sample_conductor(const BsdfParameters &m, const Surface &surface, Float, Float u, Float v,
                                TransportMode mode = TransportMode::Radiance) {
    Var result = null_scatter();
    $if (m.alpha == 0.f) {
        result = sample_smooth_conductor(m, surface, mode);
    } $else {
        const auto frame = microfacet_frame(surface, m);
        const auto wo = frame.local(surface.wo);
        $if (all(m.alpha > 0.f, wo.z > 1e-8f)) {
            const auto wm = ggx_visible_normal(wo, m.alpha, alpha_y(m), u, v);
            const auto wi_l = normalize_safe(wm * (2.f * dot(wo, wm)) - wo, 1e-30f);
            $if (wi_l.z > 1e-8f) {
                const auto wi = normalize_safe(frame.world(wi_l), 1e-30f);
                $if (reflection_hemisphere(surface, wi)) {
                    result = continuous_scatter(evaluate_conductor(m, surface, wi, mode), surface, wi,
                                                ScatterFlags::Reflection);
                };
            };
        };
    };
    return result;
}

} // namespace sowilo::dsl
