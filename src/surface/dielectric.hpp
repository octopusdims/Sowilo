#pragma once

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"

namespace sowilo::gpu {

inline Evaluation evaluate_dielectric(const BsdfParameters &m, const Surface &surface, V3 wi,
                                      TransportMode mode = TransportMode::Radiance) {
    Evaluation result{Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    if_((m.alpha > 0.f) & (m.eta != 1.f), [&] {
        const auto frame = microfacet_frame(surface, m);
        const auto wo = frame.local(surface.wo), incoming = frame.local(wi);
        const auto co = extract<2>(wo), ci = extract<2>(incoming);
        const auto reflection = ci > 0.f;
        Float eta = m.eta;
        if_(dot3(surface.wo, surface.ng) < 0.f, [&] { eta = 1.f / eta; });
        const auto valid =
            (reflection & reflection_hemisphere(surface, wi)) | (!reflection & transmission_hemisphere(surface, wi));
        if_((co > 1e-8f) & (absolute(ci) > 1e-8f) & valid, [&] {
            Float3 h = wo + scale(incoming, eta);
            if_(reflection, [&] { h = wo + incoming; });
            if_(dot3(h, h) > 1e-20f, [&] {
                Float3 wm = normalized(h);
                if_(extract<2>(wm) < 0.f, [&] { wm = -wm; });
                const auto om = dot3(wo, wm), im = dot3(incoming, wm);
                if_((om > 0.f) & (im * ci > 0.f), [&] {
                    const auto d = ggx_D(wm, m.alpha, alpha_y(m));
                    const auto lo = ggx_lambda(wo, m.alpha, alpha_y(m)), li = ggx_lambda(incoming, m.alpha, alpha_y(m));
                    const auto g = 1.f / (1.f + lo + li);
                    const auto normal_pdf = d * om / ((1.f + lo) * co);
                    const auto r = dielectric_fresnel(om, eta);
                    Float f = 0.f, pdf = 0.f;
                    if_else(
                        reflection,
                        [&] {
                            f = r * d * g / (4.f * co * ci);
                            pdf = normal_pdf * r / (4.f * om);
                        },
                        [&] {
                            const auto denominator = im + om / eta;
                            if_(absolute(denominator) > 1e-10f, [&] {
                                const auto jacobian = absolute(im) / (denominator * denominator);
                                f = (1.f - r) * d * g * jacobian * om / absolute(co * ci);
                                if (mode == TransportMode::Radiance) f = f / (eta * eta);
                                pdf = normal_pdf * (1.f - r) * jacobian;
                            });
                        });
                    result.f = splat(f * shading_correction(surface, wi, mode));
                    result.pdf = solid_angle_pdf(pdf);
                });
            });
        });
    });
    return result;
}

inline Scatter sample_smooth_dielectric(const BsdfParameters &m, const Surface &surface, F component,
                                        TransportMode mode) {
    auto result = null_scatter();
    // The medium belongs to the geometric boundary; smoothing only changes
    // the scattering frame, not which side of that boundary contains glass.
    Float3 n = surface.ns;
    Float eta = m.eta;
    if_(dot3(surface.wo, surface.ng) < 0.f, [&] { eta = 1.f / eta; });
    if_(dot3(surface.wo, n) < 0.f, [&] { n = -n; });
    // An index-matched boundary is an exact straight-through event, including
    // grazing incidence where 1-cos^2 can round to one in FP32.
    if_else(
        eta == 1.f,
        [&] {
            if_(transmission_hemisphere(surface, -surface.wo), [&] {
                result = discrete_scatter(-surface.wo, splat(Float{1.f}), Float{1.f}, ScatterFlags::Transmission);
            });
        },
        [&] {
            auto cos_i = clamp(dot3(surface.wo, n), 0.f, 1.f);
            if_(cos_i > 0.f, [&] {
                auto reflectance = dielectric_fresnel(cos_i, eta);
                if_else((component < reflectance) | (reflectance >= 1.f),
                        [&] {
                            auto wi = normalized(scale(n, 2.f * cos_i) - surface.wo);
                            if_(reflection_hemisphere(surface, wi), [&] {
                                result =
                                    discrete_scatter(wi, splat(reflectance), reflectance, ScatterFlags::Reflection);
                            });
                        },
                        [&] {
                            auto sin2_t = maximum(1.f - cos_i * cos_i, 0.f) / (eta * eta);
                            if_(sin2_t < 1.f, [&] {
                                auto cos_t = sqrt(maximum(1.f - sin2_t, 0.f));
                                auto wi = normalized(scale(surface.wo, -1.f / eta) + scale(n, cos_i / eta - cos_t));
                                if_(transmission_hemisphere(surface, wi), [&] {
                                    auto transmittance = 1.f - reflectance;
                                    Float3 coefficient = splat(transmittance);
                                    if (mode == TransportMode::Radiance)
                                        coefficient = scale(coefficient, 1.f / (eta * eta));
                                    result = discrete_scatter(wi, coefficient, transmittance,
                                                              ScatterFlags::Transmission, eta);
                                });
                            });
                        });
            });
        });
    return result;
}

inline Scatter sample_dielectric(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                                 TransportMode mode = TransportMode::Radiance) {
    auto result = null_scatter();
    if_else((m.alpha == 0.f) | (m.eta == 1.f), [&] { result = sample_smooth_dielectric(m, surface, component, mode); },
            [&] {
                const auto frame = microfacet_frame(surface, m);
                const auto wo = frame.local(surface.wo);
                Float eta = m.eta;
                if_(dot3(surface.wo, surface.ng) < 0.f, [&] { eta = 1.f / eta; });
                if_(extract<2>(wo) > 1e-8f, [&] {
                    const auto wm = ggx_visible_normal(wo, m.alpha, alpha_y(m), u, v);
                    const auto cosine = clamp(dot3(wo, wm), 0.f, 1.f);
                    const auto r = dielectric_fresnel(cosine, eta);
                    if_else((component < r) | (r >= 1.f),
                            [&] {
                                const auto incoming = scale(wm, 2.f * cosine) - wo;
                                if_(extract<2>(incoming) > 1e-8f, [&] {
                                    const auto wi = normalized(frame.world(incoming));
                                    result = continuous_scatter(evaluate_dielectric(m, surface, wi, mode), surface, wi,
                                                                ScatterFlags::Reflection);
                                });
                            },
                            [&] {
                                const auto sin2_t = maximum(1.f - cosine * cosine, 0.f) / (eta * eta);
                                if_(sin2_t < 1.f, [&] {
                                    const auto incoming = scale(wo, -1.f / eta) +
                                                          scale(wm, cosine / eta - sqrt(maximum(1.f - sin2_t, 0.f)));
                                    if_(extract<2>(incoming) < -1e-8f, [&] {
                                        const auto wi = normalized(frame.world(incoming));
                                        result = continuous_scatter(evaluate_dielectric(m, surface, wi, mode), surface,
                                                                    wi, ScatterFlags::Transmission);
                                        if_(has_measure(result.pdf, PdfMeasure::SolidAngle), [&] { result.eta = eta; });
                                    });
                                });
                            });
                });
            });
    return result;
}

} // namespace sowilo::gpu
