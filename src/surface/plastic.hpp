#pragma once

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"
#include "core/warp.hpp"

namespace sowilo::dsl {

enum class PlasticAbsorption { Full, Zero, Mixed };

inline Float substrate_probability(const BsdfParameters &m, F cosine_o,
                                   PlasticAbsorption absorption_mode = PlasticAbsorption::Full) {
    auto fresnel = dielectric_fresnel(cosine_o, m.eta.load());
    Var<float> average_t = 1.f;
    auto absorb = [&] {
        auto absorption =
            (extract<0>(m.absorption.load()) + extract<1>(m.absorption.load()) + extract<2>(m.absorption.load())) / 3.f;
        average_t.store(exp(-2.f * absorption * m.thickness.load()));
    };
    if (absorption_mode == PlasticAbsorption::Full) absorb();
    else if (absorption_mode == PlasticAbsorption::Mixed) if_(!m.zero_absorption.load(), absorb);
    auto color = (extract<0>(m.color.load()) + extract<1>(m.color.load()) + extract<2>(m.color.load())) / 3.f;
    auto diffuse = maximum(color * average_t.load() * (1.f - fresnel), 0.f);
    auto total = diffuse + fresnel;
    Var<float> probability = 0.f;
    if_(total > 0.f, [&] { probability.store(diffuse / total); });
    return probability.load();
}

inline Evaluation evaluate_plastic(const BsdfParameters &m, const Surface &surface, V3 wi,
                                   TransportMode mode = TransportMode::Radiance,
                                   PlasticAbsorption absorption_mode = PlasticAbsorption::Full) {
    auto frame = microfacet_frame(surface, m);
    auto wo_l = frame.local(surface.wo.load());
    auto wi_l = frame.local(wi);
    auto co = extract<2>(wo_l);
    auto ci = extract<2>(wi_l);
    Var<runes::float3> f = runes::float3{};
    Var<float> pdf = 0.f;
    if_((co > 1e-8f) & (ci > 1e-8f) & reflection_hemisphere(surface, wi), [&] {
        auto wm = normalized(wo_l + wi_l);
        auto wo_wm = maximum(absolute(dot3(wo_l, wm)), 1e-8f);
        auto d = ggx_D(wm, m.alpha.load(), alpha_y(m));
        auto go = 1.f / (1.f + ggx_lambda(wo_l, m.alpha.load(), alpha_y(m)));
        auto g =
            1.f / (1.f + ggx_lambda(wo_l, m.alpha.load(), alpha_y(m)) + ggx_lambda(wi_l, m.alpha.load(), alpha_y(m)));
        auto coat = dielectric_fresnel(wo_wm, m.eta.load()) * d * g / (4.f * co * ci);
        auto fi = dielectric_fresnel(ci, m.eta.load());
        auto fo = dielectric_fresnel(co, m.eta.load());
        auto fdr = diffuse_fresnel(m.eta.load());
        auto compensation = make_float3(1.f / maximum(1.f - extract<0>(m.color.load()) * fdr, 1e-4f),
                                        1.f / maximum(1.f - extract<1>(m.color.load()) * fdr, 1e-4f),
                                        1.f / maximum(1.f - extract<2>(m.color.load()) * fdr, 1e-4f));
        Var<runes::float3> attenuation = runes::float3{1.f, 1.f, 1.f};
        auto absorb = [&] {
            auto path = m.thickness.load() * (1.f / maximum(co, 1e-6f) + 1.f / maximum(ci, 1e-6f));
            attenuation.store(exp(scale(m.absorption.load(), -path)));
        };
        if (absorption_mode == PlasticAbsorption::Full) absorb();
        else if (absorption_mode == PlasticAbsorption::Mixed) if_(!m.zero_absorption.load(), absorb);
        auto substrate = scale(m.color.load() * compensation * attenuation.load(),
                               (1.f - fi) * (1.f - fo) / (m.eta.load() * m.eta.load() * pi));
        f.store(splat(coat) + substrate);
        auto p_diffuse = substrate_probability(m, co, absorption_mode);
        auto p_coat = d * go / (4.f * co);
        pdf.store((1.f - p_diffuse) * p_coat + p_diffuse * ci / pi);
        f.store(scale(f.load(), shading_correction(surface, wi, mode)));
    });
    return {f.load(), solid_angle_pdf(pdf.load())};
}

inline Scatter sample_plastic(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                              TransportMode mode = TransportMode::Radiance,
                              PlasticAbsorption absorption_mode = PlasticAbsorption::Full) {
    auto frame = microfacet_frame(surface, m);
    auto wo = frame.local(surface.wo.load());
    auto result = null_scatter();
    if_(extract<2>(wo) > 1e-8f, [&] {
        Var<runes::float3> wi_local = cosine_hemisphere(u, v);
        auto probability = substrate_probability(m, extract<2>(wo), absorption_mode);
        if_(component >= probability, [&] {
            auto wm = ggx_visible_normal(wo, m.alpha.load(), alpha_y(m), u, v);
            wi_local.store(normalized(scale(wm, 2.f * dot3(wo, wm)) - wo));
        });
        // VNDF reflection can land below the surface. It is a null sample,
        // rather than a renormalized or resampled proposal.
        if_(extract<2>(wi_local.load()) > 0.f, [&] {
            auto wi = normalized(frame.world(wi_local.load()));
            if_(reflection_hemisphere(surface, wi), [&] {
                auto evaluation = evaluate_plastic(m, surface, wi, mode, absorption_mode);
                result.store(continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection));
            });
        });
    });
    return result;
}

} // namespace sowilo::dsl
