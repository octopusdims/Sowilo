#pragma once
#include <numbers>

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"
#include "sampling/pcg.hpp"
#include "sampling/warp.hpp"
#include "surface/conductor.hpp"
#include "surface/matte.hpp"

namespace sowilo::gpu {

// Dielectric interface over an opaque substrate, separated by a unit-extinction
// medium. Thickness is optical depth; albedo controls scattering versus absorption.
namespace coating {

struct BoundarySample {
    Var<runes::float3> wi;
    Var<float> weight;
    Var<bool> valid;
};

// Samples only the selected event. Fresnel is therefore in weight, not in the
// event probability. The f*cos/pdf cancellation is evaluated algebraically to
// avoid the singular BTDF Jacobian when eta approaches one.
inline BoundarySample boundary(V3 wo, F alpha, F eta, F u, F v, bool reflection, TransportMode mode) {
    BoundarySample result{Float3{runes::float3{}}, Float{0.f}, Bool{false}};
    Var<float> sign = 1.f, relative_eta = eta;
    if_(extract<2>(wo) < 0.f, [&] {
        sign.store(-1.f);
        relative_eta.store(1.f / eta);
    });
    auto outgoing = scale(wo, sign.load());
    if_(extract<2>(outgoing) > 1e-7f, [&] {
        Var<runes::float3> wm = runes::float3{0, 0, 1};
        if_((alpha > 0.f) & (eta != 1.f), [&] { wm.store(ggx_visible_normal(outgoing, alpha, u, v)); });
        auto cosine = clamp(dot3(outgoing, wm.load()), 0.f, 1.f);
        auto fresnel = dielectric_fresnel(cosine, relative_eta.load());
        Var<runes::float3> incoming = runes::float3{};
        Var<bool> valid = false;
        if (reflection) {
            incoming.store(normalized(scale(wm.load(), 2.f * cosine) - outgoing));
            valid.store((extract<2>(incoming.load()) > 1e-7f) & (fresnel > 0.f));
        } else {
            auto sin2_t = maximum(1.f - cosine * cosine, 0.f) / (relative_eta.load() * relative_eta.load());
            if_(sin2_t < 1.f, [&] {
                auto ct = sqrt(maximum(1.f - sin2_t, 0.f));
                incoming.store(normalized(scale(outgoing, -1.f / relative_eta.load()) +
                                          scale(wm.load(), cosine / relative_eta.load() - ct)));
                valid.store((extract<2>(incoming.load()) < -1e-7f) & (fresnel < 1.f));
            });
        }
        if_(valid.load(), [&] {
            Var<float> masking = 1.f;
            if_((alpha > 0.f) & (eta != 1.f), [&] {
                const auto lambda_o = ggx_lambda(outgoing, alpha);
                masking.store((1.f + lambda_o) / (1.f + lambda_o + ggx_lambda(incoming.load(), alpha)));
            });
            result.wi.store(scale(incoming.load(), sign.load()));
            if (reflection)
                result.weight.store(fresnel * masking.load());
            else {
                result.weight.store((1.f - fresnel) * masking.load());
                if (mode == TransportMode::Radiance)
                    result.weight.store(result.weight.load() / (relative_eta.load() * relative_eta.load()));
            }
            result.valid.store(true);
        });
    });
    return result;
}

inline Float attenuation(F thickness, V3 w) { return exp(-thickness / maximum(absolute(extract<2>(w)), 1e-7f)); }

inline Float reflection_value(V3 wo, V3 wi, F alpha, F eta) {
    Var<float> result = 0.f;
    if_((alpha > 0.f) & (eta != 1.f), [&] {
        const auto wm = normalized(wo + wi);
        const auto g = 1.f / (1.f + ggx_lambda(wo, alpha) + ggx_lambda(wi, alpha));
        result.store(ggx_D(wm, alpha) * g * dielectric_fresnel(absolute(dot3(wo, wm)), eta) /
                     maximum(4.f * extract<2>(wo) * extract<2>(wi), 1e-20f));
    });
    return result.load();
}

// This external proposal is deliberately independent of the internal walk.
// Unlike a product of internal path densities, this is a true marginal PDF
// and can be used directly by the integrator's ordinary solid-angle MIS.
inline Float proposal_pdf(V3 wo, V3 wi, F alpha, F eta) {
    Var<float> result = extract<2>(wi) / pi;
    if_(eta != 1.f, [&] {
        if_else(
            alpha == 0.f, [&] { result.store(result.load() * (1.f - dielectric_fresnel(extract<2>(wo), eta))); },
            [&] {
                const auto wm = normalized(wo + wi);
                const auto reflection_pdf = ggx_D(wm, alpha) / (4.f * extract<2>(wo) * (1.f + ggx_lambda(wo, alpha)));
                result.store(.5f * (result.load() + reflection_pdf));
            });
    });
    return result.load();
}

// Both directions describe propagation, so positive g favors dot(w,wi)>0.
inline Float phase(V3 w, V3 wi, F source_g) {
    const auto g = clamp(source_g, -.99f, .99f);
    const auto denominator = maximum(1.f + g * g - 2.f * g * clamp(dot3(w, wi), -1.f, 1.f), 1e-7f);
    return (1.f - g * g) / (4.f * pi * denominator * sqrt(denominator));
}
inline Float3 sample_phase(V3 w, F source_g, F u, F v) {
    const auto g = clamp(source_g, -.99f, .99f);
    // Algebraic inverse CDF with no subtraction/division by g near isotropy.
    const auto t = 2.f * u - 1.f, denominator = 1.f + g * t;
    const auto cosine = clamp(
        (t * (1.f + g * g) + .5f * g * (3.f + t * t + g * g * (t * t - 1.f))) / (denominator * denominator), -1.f, 1.f);
    const auto sine = sqrt(maximum(1.f - cosine * cosine, 0.f)), phi = 2.f * pi * v;
    return normalized(Frame{w}.world(make_float3(sine * cos(phi), sine * sin(phi), cosine)));
}
inline Surface bottom_surface(V3 wo) {
    return {Float3{runes::float3{}},
            Float3{runes::float3{0, 0, 1}},
            Float3{runes::float3{0, 0, 1}},
            Float3{wo},
            Float2{runes::float2{}},
            Float{0.f},
            Float{0.f}};
}
inline BsdfParameters bottom_material(const BsdfParameters &m) {
    return {UInt{2u}, m.color.load(), m.absorption.load(), m.substrate_alpha.load(), Float{1.f}, Float{0.f}};
}
inline Float3 bottom_value(const BsdfParameters &m, V3 wo, V3 wi, bool conductor) {
    if (conductor) return evaluate_conductor(bottom_material(m), bottom_surface(wo), wi).f.load();
    return scale(m.color.load(), 1.f / pi);
}
inline Scatter sample_bottom(const BsdfParameters &m, V3 wo, F u, F v, bool conductor) {
    if (conductor) return sample_conductor(bottom_material(m), bottom_surface(wo), Float{0.f}, u, v);
    return sample_matte(m, bottom_surface(wo), u, v);
}

// Connect substrate visits and medium collisions to a virtual source entering
// from wi. Continue with substrate/phase samples and forced top reflection.
// This single connection strategy needs no internal MIS. A finite interaction
// bound truncates the tail; non-scattering layers have at most five bottom visits.
inline Float3 value(const BsdfParameters &m, V3 wo, V3 wi, U seed, TransportMode mode, unsigned max_depth = 10,
                    bool conductor = false, bool volumes = true) {
    Var<runes::float3> result = runes::float3{};
    const auto scattering = volumes ? maximum_component(m.layer_albedo.load()) > 0.f : Bool{false};
    if_else((m.eta.load() == 1.f) & !scattering,
            [&] {
                // Index matching makes the top interface the identity, independently
                // of its nominal roughness. This limit is exact and has no walk noise.
                result.store(scale(bottom_value(m, wo, wi, conductor),
                                   attenuation(m.thickness.load(), wo) * attenuation(m.thickness.load(), wi)));
            },
            [&] {
                result.store(splat(reflection_value(wo, wi, m.alpha.load(), m.eta.load())));
                Var<std::uint32_t> state = sampling::pcg_hash(seed ^ 0x9e3779b9u);
                auto uo = random(state), vo = random(state);
                auto entrance = boundary(wo, m.alpha.load(), m.eta.load(), uo, vo, false, mode);
                auto ui = random(state), vi = random(state);
                auto exit =
                    boundary(wi, m.alpha.load(), m.eta.load(), ui, vi, false,
                             mode == TransportMode::Radiance ? TransportMode::Importance : TransportMode::Radiance);
                if_(entrance.valid.load() & exit.valid.load(), [&] {
                    Var<runes::float3> beta = splat(entrance.weight.load());
                    Var<runes::float3> w = entrance.wi.load();
                    Var<float> z = m.thickness.load();
                    const auto exit_cosine = absolute(extract<2>(exit.wi.load()));
                    for_(0u, max_depth, 1u, [&](UInt) {
                        if_(maximum_component(beta.load()) <= 0.f, [&] { break_(); });
                        const auto wz = extract<2>(w.load());
                        const auto going_up = wz > 0.f;
                        Var<float> target = 0.f, distance = ray_max;
                        if_(going_up, [&] { target.store(m.thickness.load()); });
                        if_(absolute(wz) > 0.f, [&] { distance.store((target.load() - z.load()) / wz); });
                        Var<bool> collision = false;
                        if (volumes)
                            if_else(
                                scattering,
                                [&] {
                                    const auto free_path = -std::numbers::ln2_v<float> * log2(1.f - random(state));
                                    if_(free_path < distance.load(), [&] {
                                        collision.store(true);
                                        z.store(clamp(z.load() + wz * free_path, 0.f, m.thickness.load()));
                                        beta.store(beta.load() * m.layer_albedo.load());
                                        result.store(result.load() +
                                                     scale(beta.load(),
                                                           phase(w.load(), -exit.wi.load(), m.phase_g.load()) *
                                                               exit.weight.load() / exit_cosine *
                                                               exp(-(m.thickness.load() - z.load()) / exit_cosine)));
                                        const auto u = random(state), v = random(state);
                                        w.store(sample_phase(w.load(), m.phase_g.load(), u, v));
                                    });
                                },
                                [&] { beta.store(scale(beta.load(), exp(-distance.load()))); });
                        else
                            beta.store(scale(beta.load(), exp(-distance.load())));
                        if_(!collision.load(), [&] {
                            z.store(target.load());
                            const auto u = random(state), v = random(state);
                            if_else(
                                going_up,
                                [&] {
                                    const auto reflected =
                                        boundary(-w.load(), m.alpha.load(), m.eta.load(), u, v, true, mode);
                                    beta.store(scale(beta.load(), reflected.weight.load()));
                                    w.store(reflected.wi.load());
                                },
                                [&] {
                                    result.store(
                                        result.load() +
                                        scale(beta.load() * bottom_value(m, -w.load(), -exit.wi.load(), conductor),
                                              attenuation(m.thickness.load(), exit.wi.load()) * exit.weight.load()));
                                    const auto reflected = sample_bottom(m, -w.load(), u, v, conductor);
                                    beta.store(beta.load() * reflected.weight.load());
                                    w.store(reflected.wi.load());
                                });
                        });
                    });
                });
            });
    return result.load();
}

inline Evaluation evaluate(const BsdfParameters &m, const Surface &surface, V3 wi, TransportMode mode, bool conductor,
                           bool volumes) {
    auto frame = shading_frame(surface);
    auto outgoing = frame.local(surface.wo.load()), incoming = frame.local(wi);
    Var<runes::float3> f = runes::float3{};
    Var<float> pdf = 0.f;
    if_((extract<2>(outgoing) > 1e-7f) & (extract<2>(incoming) > 1e-7f) & reflection_hemisphere(surface, wi), [&] {
        f.store(scale(value(m, outgoing, incoming, surface.scattering_seed.load(), mode, 10, conductor, volumes),
                      shading_correction(surface, wi, mode)));
        pdf.store(proposal_pdf(outgoing, incoming, m.alpha.load(), m.eta.load()));
    });
    return {f.load(), solid_angle_pdf(pdf.load())};
}

inline Scatter sample(const BsdfParameters &m, const Surface &surface, F component, F u, F v, TransportMode mode,
                      bool conductor, bool volumes) {
    auto frame = shading_frame(surface);
    auto wo = frame.local(surface.wo.load());
    auto result = null_scatter();
    if_(extract<2>(wo) > 1e-7f, [&] {
        const auto delta = (m.alpha.load() == 0.f) & (m.eta.load() != 1.f);
        const auto fresnel = dielectric_fresnel(extract<2>(wo), m.eta.load());
        if_else(
            delta & (component < fresnel),
            [&] {
                const auto wi = normalized(frame.world(make_float3(-extract<0>(wo), -extract<1>(wo), extract<2>(wo))));
                if_(reflection_hemisphere(surface, wi),
                    [&] { result.store(discrete_scatter(wi, splat(fresnel), fresnel, ScatterFlags::Reflection)); });
            },
            [&] {
                Var<runes::float3> local = cosine_hemisphere(u, v);
                if_((m.eta.load() != 1.f) & (m.alpha.load() > 0.f) & (component < .5f), [&] {
                    const auto wm = ggx_visible_normal(wo, m.alpha.load(), u, v);
                    local.store(normalized(scale(wm, 2.f * dot3(wo, wm)) - wo));
                });
                if_(extract<2>(local.load()) > 1e-7f, [&] {
                    const auto wi = normalized(frame.world(local.load()));
                    if_(reflection_hemisphere(surface, wi), [&] {
                        result.store(continuous_scatter(evaluate(m, surface, wi, mode, conductor, volumes), surface, wi,
                                                        ScatterFlags::Reflection));
                    });
                });
            });
    });
    return result;
}

} // namespace coating
} // namespace sowilo::gpu
