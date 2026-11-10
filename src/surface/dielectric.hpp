#pragma once

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"

namespace sowilo::dsl {
namespace dielectric_detail {

inline Float relative_eta(F eta, const Surface &surface) {
    Var<float> relative = eta;
    if_(dot3(surface.wo, surface.ng) < 0.f, [&] { relative = 1.f / eta; });
    return relative.load();
}

struct VisibleNormalTerms {
    Float density;
    Float masking;
};

inline VisibleNormalTerms visible_normal_terms(const BsdfParameters &m, V3 wo, V3 wi, V3 wm, F cos_o) {
    const auto ay = alpha_y(m);
    const auto lambda_o = 1.f + ggx_lambda(wo, m.alpha, ay);
    const auto lambda_i = ggx_lambda(wi, m.alpha, ay);
    return {ggx_D(wm, m.alpha, ay) * cos_o / (lambda_o * extract<2>(wo)), lambda_o / (lambda_o + lambda_i)};
}

inline Float refraction_offset(F cos_o, F cos_t, F eta) {
    // Rationalize cos_o / eta - cos_t using Snell's law to keep the small
    // difference when the indices nearly match.
    return ((1.f - eta) / eta) * ((1.f + eta) / (cos_o + eta * cos_t));
}

inline Float transmission_density(F normal_density, F reflectance, F cos_t, F offset) {
    return normal_density * (1.f - reflectance) * cos_t / (offset * offset);
}

inline Float transport_weight(F value, F eta, TransportMode mode) {
    // Scale the contribution directly so zero stays zero when eta squared underflows.
    return mode == TransportMode::Radiance ? value / eta / eta : value;
}
} // namespace dielectric_detail

inline Evaluation evaluate_dielectric(const BsdfParameters &m, const Surface &surface, V3 wi,
                                      TransportMode mode = TransportMode::Radiance) {
    Var<sowilo::Evaluation> result;
    if_((m.alpha > 0.f) & (m.eta != 1.f), [&] {
        const auto frame = microfacet_frame(surface, m);
        const auto wo = frame.local(surface.wo), incoming = frame.local(wi);
        const auto co = extract<2>(wo), ci = extract<2>(incoming);
        const auto reflection = ci > 0.f;
        const auto eta = dielectric_detail::relative_eta(m.eta, surface);
        const auto valid =
            (reflection & reflection_hemisphere(surface, wi)) | (!reflection & transmission_hemisphere(surface, wi));
        if_((co > 1e-8f) & (absolute(ci) > 1e-8f) & valid, [&] {
            Var<runes::float3> h = wo + scale(incoming, eta);
            if_(reflection, [&] { h.store(wo + incoming); });
            if_(dot3(h.load(), h.load()) > 1e-20f, [&] {
                Var<runes::float3> wm = normalized(h.load());
                if_(extract<2>(wm.load()) < 0.f, [&] { wm.store(-wm.load()); });
                const auto om = dot3(wo, wm.load()), im = dot3(incoming, wm.load());
                if_((om > 0.f) & (im * ci > 0.f), [&] {
                    const auto normal = dielectric_detail::visible_normal_terms(m, wo, incoming, wm.load(), om);
                    const auto r = dielectric_fresnel(om, eta);
                    Var<float> pdf = 0.f, transport_eta = 1.f;
                    if_else(
                        reflection, [&] { pdf = normal.density * r / (4.f * om); },
                        [&] {
                            const auto offset = dielectric_detail::refraction_offset(om, -im, eta);
                            pdf = dielectric_detail::transmission_density(normal.density, r, -im, offset);
                            if (mode == TransportMode::Radiance) transport_eta = eta;
                        });
                    const auto density = solid_angle_pdf(pdf.load());
                    const auto value =
                        density.value * normal.masking * shading_correction(surface, wi, mode) / absolute(ci);
                    result = Evaluation{splat(dielectric_detail::transport_weight(value, transport_eta.load(), mode)),
                                        density};
                });
            });
        });
    });
    return result.load();
}

inline Scatter sample_smooth_dielectric(const BsdfParameters &m, const Surface &surface, F component,
                                        TransportMode mode) {
    Var<sowilo::Scatter> result{null_scatter()};
    // The medium belongs to the geometric boundary; smoothing only changes
    // the scattering frame, not which side of that boundary contains glass.
    Var<runes::float3> n = surface.ns;
    const auto eta = dielectric_detail::relative_eta(m.eta, surface);
    if_(dot3(surface.wo, n.load()) < 0.f, [&] { n.store(-n.load()); });
    // An index-matched boundary is an exact straight-through event, including
    // grazing incidence where 1-cos^2 can round to one in FP32.
    if_else(
        eta == 1.f,
        [&] {
            if_(transmission_hemisphere(surface, -surface.wo), [&] {
                result.store(discrete_scatter(-surface.wo, splat(Float{1.f}), Float{1.f}, ScatterFlags::Transmission));
            });
        },
        [&] {
            auto cos_i = clamp(dot3(surface.wo, n.load()), 0.f, 1.f);
            if_(cos_i > 0.f, [&] {
                auto reflectance = dielectric_fresnel(cos_i, eta);
                if_else((component < reflectance) | (reflectance >= 1.f),
                        [&] {
                            auto wi = normalized(scale(n.load(), 2.f * cos_i) - surface.wo);
                            if_(reflection_hemisphere(surface, wi), [&] {
                                result.store(
                                    discrete_scatter(wi, splat(reflectance), reflectance, ScatterFlags::Reflection));
                            });
                        },
                        [&] {
                            auto sin2_t = maximum(1.f - cos_i * cos_i, 0.f) / (eta * eta);
                            if_(sin2_t < 1.f, [&] {
                                auto cos_t = sqrt(maximum(1.f - sin2_t, 0.f));
                                auto wi =
                                    normalized(scale(surface.wo, -1.f / eta) + scale(n.load(), cos_i / eta - cos_t));
                                if_(transmission_hemisphere(surface, wi), [&] {
                                    const auto transmittance = 1.f - reflectance;
                                    const auto coefficient =
                                        dielectric_detail::transport_weight(transmittance, eta, mode);
                                    result.store(discrete_scatter(wi, splat(coefficient), transmittance,
                                                                  ScatterFlags::Transmission, eta));
                                });
                            });
                        });
            });
        });
    return result.load();
}

inline Scatter sample_dielectric(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                                 TransportMode mode = TransportMode::Radiance) {
    Var<sowilo::Scatter> result{null_scatter()};
    if_else(
        (m.alpha == 0.f) | (m.eta == 1.f), [&] { result.store(sample_smooth_dielectric(m, surface, component, mode)); },
        [&] {
            const auto frame = microfacet_frame(surface, m);
            const auto wo = frame.local(surface.wo);
            const auto eta = dielectric_detail::relative_eta(m.eta, surface);
            if_(extract<2>(wo) > 1e-8f, [&] {
                const auto wm = ggx_visible_normal(wo, m.alpha, alpha_y(m), u, v);
                const auto cosine = clamp(dot3(wo, wm), 0.f, 1.f);
                const auto r = dielectric_fresnel(cosine, eta);
                if_else((component < r) | (r >= 1.f),
                        [&] {
                            const auto incoming = scale(wm, 2.f * cosine) - wo;
                            if_(extract<2>(incoming) > 1e-8f, [&] {
                                const auto wi = normalized(frame.world(incoming));
                                result.store(continuous_scatter(evaluate_dielectric(m, surface, wi, mode), surface, wi,
                                                                ScatterFlags::Reflection));
                            });
                        },
                        [&] {
                            const auto sin2_t = maximum(1.f - cosine * cosine, 0.f) / (eta * eta);
                            if_(sin2_t < 1.f, [&] {
                                const auto cos_t = sqrt(1.f - sin2_t);
                                const auto offset = dielectric_detail::refraction_offset(cosine, cos_t, eta);
                                const auto incoming = scale(wo, -1.f / eta) + scale(wm, offset);
                                if_(extract<2>(incoming) < -1e-8f, [&] {
                                    const auto wi = normalized(frame.world(incoming));
                                    if_(transmission_hemisphere(surface, wi), [&] {
                                        const auto normal =
                                            dielectric_detail::visible_normal_terms(m, wo, incoming, wm, cosine);
                                        const auto density = solid_angle_pdf(
                                            dielectric_detail::transmission_density(normal.density, r, cos_t, offset));
                                        if_(has_measure(density, PdfMeasure::SolidAngle), [&] {
                                            const auto corrected =
                                                normal.masking * shading_correction(surface, wi, mode);
                                            const auto weight =
                                                dielectric_detail::transport_weight(corrected, eta, mode);
                                            result = Scatter{wi, splat(weight), density,
                                                             static_cast<unsigned>(ScatterFlags::Transmission), eta};
                                        });
                                    });
                                });
                            });
                        });
            });
        });
    return result.load();
}

} // namespace sowilo::dsl
