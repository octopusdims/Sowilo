#pragma once

#include "surface/scattering.hpp"
#include "sampling/warp.hpp"
#include <limits>

namespace sowilo::gpu {

inline Float dielectric_fresnel(F cosine, F eta) {
    auto c = clamp(cosine, 0.f, 1.f);
    auto sin2_t = maximum(1.f - c * c, 0.f) / (eta * eta);
    Float result = 1.f;
    if_(sin2_t < 1.f, [&] {
        auto ct = sqrt(maximum(1.f - sin2_t, 0.f));
        auto parallel = (eta * c - ct) / maximum(eta * c + ct, 1e-20f);
        auto perpendicular = (c - eta * ct) / maximum(c + eta * ct, 1e-20f);
        result = (parallel * parallel + perpendicular * perpendicular) * .5f;
    });
    return result;
}

// Diffuse Fresnel approximation for a dielectric coating. The branch for
// eta<1 remains meaningful for explicitly authored coating indices below 1.
inline Float diffuse_fresnel(F eta) {
    Float result = 0.f;
    if_else(eta < 1.f, [&] {
        result = -.4399f + .7099f / eta - .3319f / (eta * eta) + .0636f / (eta * eta * eta);
    }, [&] {
        result = -1.4399f / (eta * eta) + .7099f / eta + .6681f + .0636f * eta;
    });
    return clamp(result, 0.f, .999f);
}

inline Float ggx_D(V3 wm, F alpha) {
    auto sx = extract<0>(wm) / alpha;
    auto sy = extract<1>(wm) / alpha;
    auto z = extract<2>(wm);
    auto d = sx * sx + sy * sy + z * z;
    Float result = 0.f;
    if_(z > 0.f, [&] { result = 1.f / (pi * alpha * alpha * d * d); });
    return result;
}

inline Float ggx_lambda(V3 w, F alpha) {
    auto z = absolute(extract<2>(w));
    Float result = std::numeric_limits<float>::infinity();
    if_(z > 1e-8f, [&] {
        auto xy = extract<0>(w) * extract<0>(w) + extract<1>(w) * extract<1>(w);
        result = (sqrt(1.f + alpha * alpha * xy / (z * z)) - 1.f) * .5f;
    });
    return result;
}

inline Float3 ggx_visible_normal(V3 wo, F alpha, F u, F v) {
    auto vh = normalized(make_float3(alpha * extract<0>(wo), alpha * extract<1>(wo), extract<2>(wo)));
    Float3 t1 = runes::float3{1, 0, 0};
    if_(extract<2>(vh) < .99999f, [&] { t1 = normalized(cross3(Float3{runes::float3{0, 0, 1}}, vh)); });
    auto t2 = cross3(vh, t1);
    auto radius = sqrt(u);
    auto phi = v * (2.f * pi);
    auto px = radius * cos(phi);
    Float py = radius * sin(phi);
    auto blend = (1.f + extract<2>(vh)) * .5f;
    py = (1.f - blend) * sqrt(maximum(1.f - px * px, 0.f)) + blend * py;
    auto pz = sqrt(maximum(1.f - px * px - py * py, 0.f));
    auto nh = scale(t1, px) + scale(t2, py) + scale(vh, pz);
    return normalized(make_float3(alpha * extract<0>(nh), alpha * extract<1>(nh), maximum(extract<2>(nh), 1e-6f)));
}

inline Float substrate_probability(const BsdfParameters &m, F cosine_o) {
    auto fresnel = dielectric_fresnel(cosine_o, m.eta);
    auto absorption = (extract<0>(m.absorption) + extract<1>(m.absorption) + extract<2>(m.absorption)) / 3.f;
    auto average_t = exp(-2.f * absorption * m.thickness);
    auto color = (extract<0>(m.color) + extract<1>(m.color) + extract<2>(m.color)) / 3.f;
    auto diffuse = maximum(color * average_t * (1.f - fresnel), 0.f);
    auto total = diffuse + fresnel;
    Float probability = 0.f;
    if_(total > 0.f, [&] { probability = diffuse / total; });
    return probability;
}

inline Evaluation evaluate_plastic(const BsdfParameters &m, const Surface &surface, V3 wi,
                                   TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto wo_l = frame.local(surface.wo);
    auto wi_l = frame.local(wi);
    auto co = extract<2>(wo_l);
    auto ci = extract<2>(wi_l);
    Float3 f = runes::float3{};
    Float pdf = 0.f;
    if_((co > 1e-8f) & (ci > 1e-8f) & reflection_hemisphere(surface, wi), [&] {
        auto wm = normalized(wo_l + wi_l);
        auto wo_wm = maximum(absolute(dot3(wo_l, wm)), 1e-8f);
        auto d = ggx_D(wm, m.alpha);
        auto go = 1.f / (1.f + ggx_lambda(wo_l, m.alpha));
        auto g = 1.f / (1.f + ggx_lambda(wo_l, m.alpha) + ggx_lambda(wi_l, m.alpha));
        auto coat = dielectric_fresnel(wo_wm, m.eta) * d * g / (4.f * co * ci);
        auto fi = dielectric_fresnel(ci, m.eta);
        auto fo = dielectric_fresnel(co, m.eta);
        auto fdr = diffuse_fresnel(m.eta);
        auto compensation = make_float3(
            1.f / maximum(1.f - extract<0>(m.color) * fdr, 1e-4f),
            1.f / maximum(1.f - extract<1>(m.color) * fdr, 1e-4f),
            1.f / maximum(1.f - extract<2>(m.color) * fdr, 1e-4f));
        auto path = m.thickness * (1.f / maximum(co, 1e-6f) + 1.f / maximum(ci, 1e-6f));
        auto attenuation = exp(scale(m.absorption, -path));
        auto substrate = scale(m.color * compensation * attenuation, (1.f - fi) * (1.f - fo) / (m.eta * m.eta * pi));
        f = splat(coat) + substrate;
        auto p_diffuse = substrate_probability(m, co);
        auto p_coat = d * go / (4.f * co);
        pdf = (1.f - p_diffuse) * p_coat + p_diffuse * ci / pi;
        f = scale(f, shading_correction(surface, wi, mode));
    });
    return {f, solid_angle_pdf(pdf)};
}

inline Scatter sample_plastic(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                              TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto wo = frame.local(surface.wo);
    Scatter result{Float3{runes::float3{}}, Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    if_(extract<2>(wo) > 1e-8f, [&] {
        Float3 wi_local = cosine_hemisphere(u, v);
        auto probability = substrate_probability(m, extract<2>(wo));
        if_(component >= probability, [&] {
            auto wm = ggx_visible_normal(wo, m.alpha, u, v);
            wi_local = normalized(scale(wm, 2.f * dot3(wo, wm)) - wo);
        });
        // VNDF reflection can land below the surface. It is a null sample,
        // rather than a renormalized or resampled proposal.
        if_(extract<2>(wi_local) > 0.f, [&] {
            auto wi = normalized(frame.world(wi_local));
            if_(reflection_hemisphere(surface, wi), [&] {
                auto evaluation = evaluate_plastic(m, surface, wi, mode);
                result.wi = wi;
                result.f = evaluation.f;
                result.pdf = evaluation.pdf;
            });
        });
    });
    return result;
}

} // namespace sowilo::gpu
