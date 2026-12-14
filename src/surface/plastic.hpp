#pragma once
#include "core/shader.hpp"

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"
#include "core/warp.hpp"

namespace sowilo::dsl {

inline Float substrate_probability(const BsdfParameters &m, Float cosine_o) {
    auto fresnel = dielectric_fresnel(cosine_o, m.eta);
    auto absorption = (m.absorption.x + m.absorption.y + m.absorption.z) / 3.f;
    auto average_t = exp(-2.f * absorption * m.thickness);
    auto color = (m.color.x + m.color.y + m.color.z) / 3.f;
    auto diffuse = max(color * average_t * (1.f - fresnel), 0.f);
    auto total = diffuse + fresnel;
    Var probability = 0.f;
    $if (total > 0.f) {
        probability = diffuse / total;
    };
    return probability;
}

inline Evaluation evaluate_plastic(const BsdfParameters &m, const Surface &surface, Float3 wi,
                                   TransportMode mode = TransportMode::Radiance) {
    auto frame = microfacet_frame(surface, m);
    auto wo_l = frame.local(surface.wo);
    auto wi_l = frame.local(wi);
    auto co = wo_l.z;
    auto ci = wi_l.z;
    Var f = runes::float3{};
    Var pdf = 0.f;
    $if (all(co > 1e-8f, ci > 1e-8f, reflection_hemisphere(surface, wi))) {
        auto wm = normalize_safe(wo_l + wi_l, 1e-30f);
        auto wo_wm = max(abs(dot(wo_l, wm)), 1e-8f);
        auto d = ggx_D(wm, m.alpha, alpha_y(m));
        auto go = 1.f / (1.f + ggx_lambda(wo_l, m.alpha, alpha_y(m)));
        auto g = 1.f / (1.f + ggx_lambda(wo_l, m.alpha, alpha_y(m)) + ggx_lambda(wi_l, m.alpha, alpha_y(m)));
        auto coat = dielectric_fresnel(wo_wm, m.eta) * d * g / (4.f * co * ci);
        auto fi = dielectric_fresnel(ci, m.eta);
        auto fo = dielectric_fresnel(co, m.eta);
        auto fdr = diffuse_fresnel(m.eta);
        auto compensation =
            make_float3(1.f / max(1.f - m.color.x * fdr, 1e-4f), 1.f / max(1.f - m.color.y * fdr, 1e-4f),
                        1.f / max(1.f - m.color.z * fdr, 1e-4f));
        auto path = m.thickness * (1.f / max(co, 1e-6f) + 1.f / max(ci, 1e-6f));
        auto attenuation = exp(m.absorption * -path);
        auto substrate = m.color * compensation * attenuation * ((1.f - fi) * (1.f - fo) / (m.eta * m.eta * pi));
        f = coat + substrate;
        auto p_diffuse = substrate_probability(m, co);
        auto p_coat = d * go / (4.f * co);
        pdf = (1.f - p_diffuse) * p_coat + p_diffuse * ci / pi;
        f *= shading_correction(surface, wi, mode);
    };
    return {f, solid_angle_pdf(pdf)};
}

inline Scatter sample_plastic(const BsdfParameters &m, const Surface &surface, Float component, Float u, Float v,
                              TransportMode mode = TransportMode::Radiance) {
    auto frame = microfacet_frame(surface, m);
    auto wo = frame.local(surface.wo);
    Var result = null_scatter();
    $if (wo.z > 1e-8f) {
        Var wi_local = cosine_hemisphere(u, v);
        auto probability = substrate_probability(m, wo.z);
        $if (component >= probability) {
            auto wm = ggx_visible_normal(wo, m.alpha, alpha_y(m), u, v);
            wi_local = normalize_safe(wm * (2.f * dot(wo, wm)) - wo, 1e-30f);
        };
        // VNDF reflection can land below the surface. It is a null sample,
        // rather than a renormalized or resampled proposal.
        $if (wi_local.z > 0.f) {
            auto wi = normalize_safe(frame.world(wi_local), 1e-30f);
            $if (reflection_hemisphere(surface, wi)) {
                auto evaluation = evaluate_plastic(m, surface, wi, mode);
                result = continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection);
            };
        };
    };
    return result;
}

} // namespace sowilo::dsl
