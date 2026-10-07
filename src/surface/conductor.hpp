#pragma once

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"

namespace sowilo::gpu {

inline Evaluation evaluate_conductor(const BsdfParameters &m, const Surface &surface, V3 wi,
                                     TransportMode mode = TransportMode::Radiance) {
    Var<runes::float3> f = runes::float3{};
    Var<float> pdf = 0.f;
    const auto frame = microfacet_frame(surface, m);
    const auto wo_l = frame.local(surface.wo.load());
    const auto wi_l = frame.local(wi);
    const auto co = extract<2>(wo_l);
    const auto ci = extract<2>(wi_l);
    if_((m.alpha.load() > 0.f) & (co > 1e-8f) & (ci > 1e-8f) & reflection_hemisphere(surface, wi), [&] {
        const auto wm = normalized(wo_l + wi_l);
        const auto fresnel = conductor_fresnel(clamp(dot3(wo_l, wm), 0.f, 1.f), m.color.load(), m.absorption.load());
        const auto d = ggx_D(wm, m.alpha.load(), alpha_y(m));
        const auto lambda_o = ggx_lambda(wo_l, m.alpha.load(), alpha_y(m));
        const auto g = 1.f / (1.f + lambda_o + ggx_lambda(wi_l, m.alpha.load(), alpha_y(m)));
        f.store(scale(fresnel, d * g / (4.f * co * ci) * shading_correction(surface, wi, mode)));
        // VNDF normal density D(wm) G1(wo) |wo.wm| / cos(wo), followed by
        // the reflection Jacobian 1 / (4 |wo.wm|). Rejected proposals retain
        // their probability mass: this density is not hemisphere-normalized.
        pdf.store(d / (4.f * co * (1.f + lambda_o)));
    });
    return {f.load(), solid_angle_pdf(pdf.load())};
}

inline Scatter sample_smooth_conductor(const BsdfParameters &m, const Surface &surface) {
    auto result = null_scatter();
    Var<runes::float3> n = surface.ns.load();
    if_(dot3(n.load(), surface.wo.load()) < 0.f, [&] { n.store(-n.load()); });
    const auto cos_i = clamp(dot3(surface.wo.load(), n.load()), 0.f, 1.f);
    if_(cos_i > 0.f, [&] {
        const auto wi = normalized(scale(n.load(), 2.f * cos_i) - surface.wo.load());
        if_(reflection_hemisphere(surface, wi), [&] {
            result.store(discrete_scatter(wi, conductor_fresnel(cos_i, m.color.load(), m.absorption.load()), Float{1.f},
                                          ScatterFlags::Reflection));
        });
    });
    return result;
}

inline Scatter sample_conductor(const BsdfParameters &m, const Surface &surface, F, F u, F v,
                                TransportMode mode = TransportMode::Radiance) {
    auto result = null_scatter();
    if_else(
        m.alpha.load() == 0.f, [&] { result.store(sample_smooth_conductor(m, surface)); },
        [&] {
            const auto frame = microfacet_frame(surface, m);
            const auto wo = frame.local(surface.wo.load());
            if_((m.alpha.load() > 0.f) & (extract<2>(wo) > 1e-8f), [&] {
                const auto wm = ggx_visible_normal(wo, m.alpha.load(), alpha_y(m), u, v);
                const auto wi_l = normalized(scale(wm, 2.f * dot3(wo, wm)) - wo);
                if_(extract<2>(wi_l) > 1e-8f, [&] {
                    const auto wi = normalized(frame.world(wi_l));
                    if_(reflection_hemisphere(surface, wi), [&] {
                        result.store(continuous_scatter(evaluate_conductor(m, surface, wi, mode), surface, wi,
                                                        ScatterFlags::Reflection));
                    });
                });
            });
        });
    return result;
}

} // namespace sowilo::gpu
