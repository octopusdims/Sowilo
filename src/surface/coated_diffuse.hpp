#pragma once

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"
#include "sampling/pcg.hpp"
#include "sampling/warp.hpp"

namespace sowilo::gpu {

// RGB, isotropic rough dielectric over a Lambertian substrate. The medium has
// sigma_t=1 and albedo=0, so thickness is optical depth, exactly as in PBRT's
// non-scattering coateddiffuse subset. There is no volume-scattering fallback.
namespace coating {

inline Float random(UInt &state) {
    return cast<float>(sampling::pcg_step(state) >> 8u) * 0x1p-24f;
}

struct BoundarySample {
    Float3 wi;
    Float weight;
    Bool valid;
};

// Samples only the selected event. Fresnel is therefore in weight, not in the
// event probability. The f*cos/pdf cancellation is evaluated algebraically to
// avoid the singular BTDF Jacobian when eta approaches one.
inline BoundarySample boundary(V3 wo, F alpha, F eta, F u, F v,
                               bool reflection, TransportMode mode) {
    BoundarySample result{Float3{runes::float3{}}, Float{0.f}, Bool{false}};
    Float sign = 1.f, relative_eta = eta;
    if_(extract<2>(wo) < 0.f, [&] { sign = -1.f; relative_eta = 1.f / eta; });
    auto outgoing = scale(wo, sign);
    if_(extract<2>(outgoing) > 1e-7f, [&] {
        auto wm = ggx_visible_normal(outgoing, alpha, u, v);
        auto cosine = clamp(dot3(outgoing, wm), 0.f, 1.f);
        auto fresnel = dielectric_fresnel(cosine, relative_eta);
        Float3 incoming = runes::float3{};
        Bool valid = false;
        if (reflection) {
            incoming = normalized(scale(wm, 2.f * cosine) - outgoing);
            valid = (extract<2>(incoming) > 1e-7f) & (fresnel > 0.f);
        } else {
            auto sin2_t = maximum(1.f - cosine * cosine, 0.f) / (relative_eta * relative_eta);
            if_(sin2_t < 1.f, [&] {
                auto ct = sqrt(maximum(1.f - sin2_t, 0.f));
                incoming = normalized(scale(outgoing, -1.f / relative_eta) +
                                      scale(wm, cosine / relative_eta - ct));
                valid = (extract<2>(incoming) < -1e-7f) & (fresnel < 1.f);
            });
        }
        if_(valid, [&] {
            auto lambda_o = ggx_lambda(outgoing, alpha);
            auto masking = (1.f + lambda_o) / (1.f + lambda_o + ggx_lambda(incoming, alpha));
            result.wi = scale(incoming, sign);
            if (reflection) result.weight = fresnel * masking;
            else {
                result.weight = (1.f - fresnel) * masking;
                if (mode == TransportMode::Radiance)
                    result.weight = result.weight / (relative_eta * relative_eta);
            }
            result.valid = true;
        });
    });
    return result;
}

inline Float attenuation(F thickness, V3 w) {
    return exp(-thickness / maximum(absolute(extract<2>(w)), 1e-7f));
}

inline Float reflection_value(V3 wo, V3 wi, F alpha, F eta) {
    auto wm = normalized(wo + wi);
    auto g = 1.f / (1.f + ggx_lambda(wo, alpha) + ggx_lambda(wi, alpha));
    return ggx_D(wm, alpha) * g * dielectric_fresnel(absolute(dot3(wo, wm)), eta) /
           maximum(4.f * extract<2>(wo) * extract<2>(wi), 1e-20f);
}

// This external proposal is deliberately independent of the internal walk.
// Unlike a product of internal path densities, this is a true marginal PDF
// and can be used directly by the integrator's ordinary solid-angle MIS.
inline Float proposal_pdf(V3 wo, V3 wi, F alpha, F eta) {
    Float result = extract<2>(wi) / pi;
    if_(eta != 1.f, [&] {
        auto wm = normalized(wo + wi);
        auto reflection_pdf = ggx_D(wm, alpha) /
            (4.f * extract<2>(wo) * (1.f + ggx_lambda(wo, alpha)));
        result = .5f * (result + reflection_pdf);
    });
    return result;
}

// Each substrate visit connects to a virtual source transmitted from wi.
// Continuing the walk with substrate reflection and forced top reflection
// accounts for all T R (R R)^n T paths. Only one connection strategy is used,
// so there is no internal MIS and no omitted complementary connection weight.
// The hard interface-depth bound truncates the tail (PBRT defaults to 10).
inline Float3 value(const BsdfParameters &m, V3 wo, V3 wi, U seed,
                    TransportMode mode, unsigned max_depth = 10) {
    Float3 result = runes::float3{};
    if_else(m.eta == 1.f, [&] {
        // Index matching makes the top interface the identity, independently
        // of its nominal roughness. This limit is exact and has no walk noise.
        result = scale(m.color, attenuation(m.thickness, wo) * attenuation(m.thickness, wi) / pi);
    }, [&] {
        result = splat(reflection_value(wo, wi, m.alpha, m.eta));
        UInt state = sampling::pcg_hash(seed ^ 0x9e3779b9u);
        auto uo = random(state), vo = random(state);
        auto entrance = boundary(wo, m.alpha, m.eta, uo, vo, false, mode);
        auto ui = random(state), vi = random(state);
        auto exit = boundary(wi, m.alpha, m.eta, ui, vi, false,
            mode == TransportMode::Radiance ? TransportMode::Importance : TransportMode::Radiance);
        if_(entrance.valid & exit.valid, [&] {
            Float3 beta = splat(entrance.weight);
            Float3 w = entrance.wi;
            Bool alive = true;
            for_(0u, max_depth / 2u, 1u, [&](UInt) {
                if_(alive, [&] {
                    beta = scale(beta, attenuation(m.thickness, w));
                    result = result + scale(beta * m.color,
                        attenuation(m.thickness, exit.wi) * exit.weight / pi);
                    auto ub = random(state), vb = random(state);
                    w = cosine_hemisphere(ub, vb);
                    beta = scale(beta * m.color, attenuation(m.thickness, w));
                    auto ur = random(state), vr = random(state);
                    auto reflected = boundary(-w, m.alpha, m.eta, ur, vr, true, mode);
                    alive = reflected.valid & (maximum_component(beta) > 0.f);
                    beta = scale(beta, reflected.weight);
                    w = reflected.wi;
                });
            });
        });
    });
    return result;
}

} // namespace coating

inline Evaluation evaluate_coated_diffuse(const BsdfParameters &m, const Surface &surface, V3 wi,
                                          TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto outgoing = frame.local(surface.wo), incoming = frame.local(wi);
    Float3 f = runes::float3{};
    Float pdf = 0.f;
    if_((extract<2>(outgoing) > 1e-7f) & (extract<2>(incoming) > 1e-7f) &
        reflection_hemisphere(surface, wi), [&] {
        f = scale(coating::value(m, outgoing, incoming, surface.scattering_seed, mode),
                  shading_correction(surface, wi, mode));
        pdf = coating::proposal_pdf(outgoing, incoming, m.alpha, m.eta);
    });
    return {f, solid_angle_pdf(pdf)};
}

inline Scatter sample_coated_diffuse(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                                     TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto wo = frame.local(surface.wo);
    auto result = null_scatter();
    if_(extract<2>(wo) > 1e-7f, [&] {
        Float3 local = cosine_hemisphere(u, v);
        if_((m.eta != 1.f) & (component < .5f), [&] {
            auto wm = ggx_visible_normal(wo, m.alpha, u, v);
            local = normalized(scale(wm, 2.f * dot3(wo, wm)) - wo);
        });
        if_(extract<2>(local) > 1e-7f, [&] {
            auto wi = normalized(frame.world(local));
            if_(reflection_hemisphere(surface, wi), [&] {
                auto e = evaluate_coated_diffuse(m, surface, wi, mode);
                result = continuous_scatter(e, surface, wi, ScatterFlags::Reflection);
            });
        });
    });
    return result;
}

} // namespace sowilo::gpu
