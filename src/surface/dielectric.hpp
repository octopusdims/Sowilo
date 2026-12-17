#pragma once
#include "core/shader.hpp"

#include "surface/fresnel.hpp"
#include "surface/microfacet.hpp"

namespace sowilo::dsl {
namespace dielectric_detail {

inline Float relative_eta(Float eta, const Surface &surface) {
    Var relative = eta;
    $if (dot(surface.wo, surface.ng) < 0.f) {
        relative = 1.f / eta;
    };
    return relative;
}

struct VisibleNormalTerms {
    Float density;
    Float masking;
};

inline VisibleNormalTerms visible_normal_terms(const BsdfParameters &m, Float3 wo, Float3 wi, Float3 wm, Float cos_o) {
    const auto ay = alpha_y(m);
    const auto lambda_o = 1.f + ggx_lambda(wo, m.alpha, ay);
    const auto lambda_i = ggx_lambda(wi, m.alpha, ay);
    return {ggx_D(wm, m.alpha, ay) * cos_o / (lambda_o * wo.z), lambda_o / (lambda_o + lambda_i)};
}

inline Float refraction_offset(Float cos_o, Float cos_t, Float eta) {
    // Rationalize cos_o / eta - cos_t using Snell's law to keep the small
    // difference when the indices nearly match.
    return ((1.f - eta) / eta) * ((1.f + eta) / (cos_o + eta * cos_t));
}

inline Float transmission_density(Float normal_density, Float reflectance, Float cos_t, Float offset) {
    return normal_density * (1.f - reflectance) * cos_t / (offset * offset);
}

inline Float transport_weight(Float value, Float eta, TransportMode mode) {
    // Scale the contribution directly so zero stays zero when eta squared underflows.
    return mode == TransportMode::Radiance ? value / eta / eta : value;
}
} // namespace dielectric_detail

inline Evaluation evaluate_dielectric(const BsdfParameters &m, const Surface &surface, Float3 wi,
                                      TransportMode mode = TransportMode::Radiance) {
    Var<sowilo::Evaluation> result;
    $if (all(m.alpha > 0.f, m.eta != 1.f)) {
        const auto frame = microfacet_frame(surface, m);
        const auto wo = frame.local(surface.wo), incoming = frame.local(wi);
        const auto co = wo.z, ci = incoming.z;
        const auto reflection = ci > 0.f;
        const auto eta = dielectric_detail::relative_eta(m.eta, surface);
        const auto valid = any(all(reflection, reflection_hemisphere(surface, wi)),
                               all(!reflection, transmission_hemisphere(surface, wi)));
        const auto abs_ci = abs(ci);
        $if (all(co > 1e-8f, abs_ci > 1e-8f, valid)) {
            Var h = wo + incoming * eta;
            $if (reflection) {
                h = wo + incoming;
            };
            $if (dot(h, h) > 1e-20f) {
                Var wm = normalize_safe(h, 1e-30f);
                $if (wm.z < 0.f) {
                    wm = -wm;
                };
                const auto om = dot(wo, wm), im = dot(incoming, wm);
                $if (all(om > 0.f, im * ci > 0.f)) {
                    const auto normal = dielectric_detail::visible_normal_terms(m, wo, incoming, wm, om);
                    const auto r = dielectric_fresnel(om, eta);
                    Var pdf = 0.f, transport_eta = 1.f;
                    $if (reflection) {
                        pdf = normal.density * r / (4.f * om);
                    } $else {
                        const auto offset = dielectric_detail::refraction_offset(om, -im, eta);
                        pdf = dielectric_detail::transmission_density(normal.density, r, -im, offset);
                        if (mode == TransportMode::Radiance) transport_eta = eta;
                    };
                    const auto density = solid_angle_pdf(pdf);
                    const auto value = density.value * normal.masking * shading_correction(surface, wi, mode) / abs_ci;
                    result =
                        Evaluation{Float3{dielectric_detail::transport_weight(value, transport_eta, mode)}, density};
                };
            };
        };
    };
    return result;
}

inline Scatter sample_smooth_dielectric(const BsdfParameters &m, const Surface &surface, Float component,
                                        TransportMode mode) {
    Var result = null_scatter();
    // The medium belongs to the geometric boundary; smoothing only changes
    // the scattering frame, not which side of that boundary contains glass.
    Var n = surface.ns;
    const auto eta = dielectric_detail::relative_eta(m.eta, surface);
    $if (dot(surface.wo, n) < 0.f) {
        n = -n;
    };
    // An index-matched boundary is an exact straight-through event, including
    // grazing incidence where 1-cos^2 can round to one in FP32.
    $if (eta == 1.f) {
        $if (transmission_hemisphere(surface, -surface.wo)) {
            result = discrete_scatter(-surface.wo, Float3{1.f}, 1.f, ScatterFlags::Transmission);
        };
    } $else {
        auto cos_i = clamp(dot(surface.wo, n), 0.f, 1.f);
        $if (cos_i > 0.f) {
            auto reflectance = dielectric_fresnel(cos_i, eta);
            $if (any(component < reflectance, reflectance >= 1.f)) {
                auto wi = normalize_safe(n * (2.f * cos_i) - surface.wo, 1e-30f);
                $if (reflection_hemisphere(surface, wi)) {
                    result =
                        specular_scatter(surface, wi, Float3{reflectance}, reflectance, ScatterFlags::Reflection, mode);
                };
            } $else {
                auto sin2_t = max(1.f - cos_i * cos_i, 0.f) / (eta * eta);
                $if (sin2_t < 1.f) {
                    auto cos_t = sqrt(max(1.f - sin2_t, 0.f));
                    auto wi = normalize_safe(surface.wo * (-1.f / eta) + n * (cos_i / eta - cos_t), 1e-30f);
                    $if (transmission_hemisphere(surface, wi)) {
                        const auto transmittance = 1.f - reflectance;
                        const auto coefficient = dielectric_detail::transport_weight(transmittance, eta, mode);
                        result = specular_scatter(surface, wi, Float3{coefficient}, transmittance,
                                                  ScatterFlags::Transmission, mode, eta);
                    };
                };
            };
        };
    };
    return result;
}

inline Scatter sample_dielectric(const BsdfParameters &m, const Surface &surface, Float component, Float u, Float v,
                                 TransportMode mode = TransportMode::Radiance) {
    Var result = null_scatter();
    $if (any(m.alpha == 0.f, m.eta == 1.f)) {
        result = sample_smooth_dielectric(m, surface, component, mode);
    } $else {
        const auto frame = microfacet_frame(surface, m);
        const auto wo = frame.local(surface.wo);
        const auto eta = dielectric_detail::relative_eta(m.eta, surface);
        $if (wo.z > 1e-8f) {
            const auto wm = ggx_visible_normal(wo, m.alpha, alpha_y(m), u, v);
            const auto cosine = clamp(dot(wo, wm), 0.f, 1.f);
            const auto r = dielectric_fresnel(cosine, eta);
            $if (any(component < r, r >= 1.f)) {
                const auto incoming = wm * (2.f * cosine) - wo;
                $if (incoming.z > 1e-8f) {
                    const auto wi = normalize_safe(frame.world(incoming), 1e-30f);
                    result = continuous_scatter(evaluate_dielectric(m, surface, wi, mode), surface, wi,
                                                ScatterFlags::Reflection);
                };
            } $else {
                const auto sin2_t = max(1.f - cosine * cosine, 0.f) / (eta * eta);
                $if (sin2_t < 1.f) {
                    const auto cos_t = sqrt(1.f - sin2_t);
                    const auto offset = dielectric_detail::refraction_offset(cosine, cos_t, eta);
                    const auto incoming = wo * (-1.f / eta) + wm * offset;
                    $if (incoming.z < -1e-8f) {
                        const auto wi = normalize_safe(frame.world(incoming), 1e-30f);
                        $if (transmission_hemisphere(surface, wi)) {
                            const auto normal = dielectric_detail::visible_normal_terms(m, wo, incoming, wm, cosine);
                            const auto density = solid_angle_pdf(
                                dielectric_detail::transmission_density(normal.density, r, cos_t, offset));
                            $if (has_measure(density, PdfMeasure::SolidAngle)) {
                                const auto corrected = normal.masking * shading_correction(surface, wi, mode);
                                const auto weight = dielectric_detail::transport_weight(corrected, eta, mode);
                                result = Scatter{wi, Float3{weight}, density,
                                                 static_cast<unsigned>(ScatterFlags::Transmission), eta};
                            };
                        };
                    };
                };
            };
        };
    };
    return result;
}

} // namespace sowilo::dsl
