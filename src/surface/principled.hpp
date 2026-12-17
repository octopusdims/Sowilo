#pragma once
#include "core/shader.hpp"
#include "surface/dielectric.hpp"
#include "core/warp.hpp"
#include <numbers>

namespace sowilo::dsl {
namespace principled_detail {
inline Float schlick_weight(Float cosine) {
    const auto a = clamp(1.f - cosine, 0.f, 1.f), a2 = a * a;
    return a2 * a2 * a;
}
inline Float3 tint(Float3 color) {
    const auto y = .3f * color.x + .6f * color.y + .1f * color.z;
    Var result = Float3{1.f};
    $if (y > 0.f) {
        result = color * (1.f / y);
    };
    return result;
}
inline Float3 mix_color(Float3 a, Float3 b, Float t) { return a * (1.f - t) + b * t; }
inline Float3 schlick(Float3 r0, Float cosine) { return r0 + (1.f - r0) * schlick_weight(cosine); }
inline Frame frame(const Surface &surface, const BsdfParameters &m) {
    auto result = shading_frame(surface);
    $if (m.principled.anisotropy > 0.f) {
        const auto tangent = surface.dpdu - result.normal * dot(surface.dpdu, result.normal);
        $if (dot(tangent, tangent) > 1e-20f) {
            result.tangent = normalize_safe(tangent, 1e-30f);
            result.bitangent = cross(result.normal, result.tangent);
        };
    };
    return result;
}
inline Float2 axes(const BsdfParameters &m, bool transmission = false) {
    Var alpha = m.alpha;
    if (transmission)
        $if (m.principled.thin) {
            const auto scale = .65f * m.eta - .35f;
            alpha = alpha * scale * scale;
        };
    const auto aspect = sqrt(1.f - .9f * m.principled.anisotropy);
    return make_float2(max(alpha / aspect, 1e-6f), max(alpha * aspect, 1e-6f));
}
inline Float g1(Float3 w, Float2 axes) { return 1.f / (1.f + ggx_lambda(w, axes.x, axes.y)); }
inline Float distribution(Float3 h, Float2 axes) { return ggx_D(h, axes.x, axes.y); }
inline Float relative_eta(const BsdfParameters &m, const Surface &surface) {
    Var eta = m.eta;
    $if (all(!m.principled.thin, dot(surface.wo, surface.ng) < 0.f)) {
        eta = 1.f / m.eta;
    };
    return eta;
}
inline Float3 fresnel(const BsdfParameters &m, Float cosine, Float eta) {
    const auto p = m.principled;
    const auto f = dielectric_fresnel(cosine, eta);
    const auto ratio = (eta - 1.f) / (eta + 1.f);
    const auto tinted = schlick(tint(m.color) * (ratio * ratio), cosine);
    const auto dielectric = mix_color(Float3{f}, tinted, p.specular_tint * (1.f - p.specular_transmission));
    return mix_color(dielectric, schlick(m.color, cosine), p.metallic);
}
inline Float coat_alpha(const BsdfParameters &m) {
    return .1f * (1.f - m.principled.clearcoat_gloss) + .001f * m.principled.clearcoat_gloss;
}
inline Float gtr1(Float3 h, Float alpha) {
    const auto a2 = alpha * alpha;
    // Preserve sin(theta)^2 directly: subtracting cos(theta)^2 from one
    // loses the narrow alpha=0.001 clearcoat peak in single precision.
    const auto x = h.x, y = h.y, z = h.z;
    return (a2 - 1.f) / (pi * (std::numbers::ln2_v<float> * log2(a2)) * (x * x + y * y + a2 * z * z));
}
struct Weights {
    Float diffuse, back, reflection, transmission, coat, total;
};
inline Weights weights(const BsdfParameters &m) {
    const auto p = m.principled;
    const auto diffuse = (1.f - p.metallic) * (1.f - p.specular_transmission);
    Var dt = 0.f;
    $if (p.thin) {
        dt = .5f * p.diffuse_transmission;
    };
    // Nonzero support includes microsurface retroreflection and sheen even
    // when all Lambertian energy has been moved to the back side.
    const auto front = diffuse * (1.f - dt + sqrt(m.alpha) + p.sheen);
    const auto back = diffuse * dt;
    const auto transmission = (1.f - p.metallic) * p.specular_transmission;
    const auto coat = .25f * p.clearcoat;
    return {front, back, 1.f, transmission, coat, front + back + 1.f + transmission + coat};
}
} // namespace principled_detail

// Surface form of Burley 2015 (zero subsurface distance). Smith masking is
// separable, the metallic Fresnel is Schlick, and the dielectric uses exact
// Fresnel except for the authored artistic specular tint. Clearcoat remains
// the original GTR1 lobe. These additive lobes are not globally energy-clamped.
inline Evaluation evaluate_principled(const BsdfParameters &m, const Surface &surface, Float3 wi,
                                      TransportMode mode = TransportMode::Radiance) {
    using namespace principled_detail;
    const auto basis = frame(surface, m);
    const auto o = basis.local(surface.wo), i = basis.local(wi);
    const auto co = o.z, ci = i.z;
    const auto w = weights(m);
    const auto p = m.principled;
    const auto eta = relative_eta(m, surface);
    const auto ax = axes(m);
    Var f = runes::float3{};
    Var pdf = 0.f;
    $if (all(co > 1e-8f, abs(ci) > 1e-8f)) {
        const auto diffuse_weight = (1.f - p.metallic) * (1.f - p.specular_transmission);
        $if (all(ci > 0.f, reflection_hemisphere(surface, wi))) {
            const auto h = normalize_safe(o + i, 1e-30f);
            const auto om = max(dot(o, h), 1e-8f);
            const auto fl = schlick_weight(ci), fv = schlick_weight(co);
            const auto rr = 2.f * sqrt(m.alpha) * om * om;
            const auto retro = rr * (fl + fv + fl * fv * (rr - 1.f));
            Var dt = 0.f, shape = 1.f;
            $if (p.thin) {
                dt = .5f * p.diffuse_transmission;
                const auto fss90 = sqrt(m.alpha) * om * om;
                const auto fss = (1.f + (fss90 - 1.f) * fl) * (1.f + (fss90 - 1.f) * fv);
                const auto ss = 1.25f * (fss * (1.f / (ci + co) - .5f) + .5f);
                shape = 1.f - p.flatness + p.flatness * ss;
            };
            const auto lambert = (1.f - dt) * shape * (1.f - .5f * fl) * (1.f - .5f * fv);
            const auto sheen = mix_color(Float3{1.f}, tint(m.color), p.sheen_tint) * (p.sheen * schlick_weight(om));
            f = (m.color * ((lambert + retro) / pi) + sheen) * diffuse_weight;
            pdf = w.diffuse * ci / pi;
            $if (m.alpha > 0.f) {
                const auto d = distribution(h, ax), go = g1(o, ax), gi = g1(i, ax);
                f += fresnel(m, om, eta) * (d * go * gi / (4.f * co * ci));
                pdf += w.reflection * d * go / (4.f * co);
            };
            const auto d = gtr1(h, coat_alpha(m));
            const auto coat_f = .04f + .96f * schlick_weight(om);
            const Float2 coat_axes{runes::float2{.25f, .25f}};
            f += (.25f * p.clearcoat * d * coat_f * g1(o, coat_axes) * g1(i, coat_axes) / (4.f * co * ci));
            pdf += w.coat * d * h.z / (4.f * om);
        };
        $if (all(ci < 0.f, transmission_hemisphere(surface, wi))) {
            const auto ai = -ci;
            f = m.color * (w.back / pi);
            pdf = w.back * ai / pi;
            $if (all(m.alpha > 0.f, eta != 1.f)) {
                $if (p.thin) {
                    const auto reflected = make_float3(i.x, i.y, ai);
                    const auto h = normalize_safe(o + reflected, 1e-30f);
                    const auto om = max(dot(o, h), 1e-8f);
                    const auto at = axes(m, true);
                    const auto d = distribution(h, at), go = g1(o, at);
                    const auto t = (1.f - p.metallic) * p.specular_transmission * (1.f - dielectric_fresnel(om, eta));
                    f += (t * d * go * g1(reflected, at) / (4.f * co * ai));
                    pdf += w.transmission * d * go / (4.f * co);
                } $else {
                    const auto sum = o + i * eta;
                    $if (dot(sum, sum) > 1e-20f) {
                        Var h = normalize_safe(sum, 1e-30f);
                        $if (h.z < 0.f) {
                            h = -h;
                        };
                        const auto om = dot(o, h), im = dot(i, h);
                        $if (all(om > 0.f, im < 0.f)) {
                            const auto offset = dielectric_detail::refraction_offset(om, -im, eta);
                            const auto normal_pdf = distribution(h, ax) * g1(o, ax) * om / co;
                            const auto transmission_pdf = normal_pdf * (-im) / (offset * offset);
                            const auto t =
                                (1.f - p.metallic) * p.specular_transmission * (1.f - dielectric_fresnel(om, eta));
                            const auto ft =
                                dielectric_detail::transport_weight(t * transmission_pdf * g1(i, ax) / ai, eta, mode);
                            f += ft;
                            pdf += w.transmission * transmission_pdf;
                        };
                    };
                };
            };
        };
    };
    return {f * shading_correction(surface, wi, mode), solid_angle_pdf(pdf / w.total)};
}

inline Scatter sample_principled(const BsdfParameters &m, const Surface &surface, Float component, Float u, Float v,
                                 TransportMode mode = TransportMode::Radiance) {
    using namespace principled_detail;
    const auto basis = frame(surface, m);
    const auto w = weights(m);
    const auto o = basis.local(surface.wo);
    const auto co = o.z, eta = relative_eta(m, surface);
    Var result = null_scatter();
    $if (co > 1e-8f) {
        const auto draw = component * w.total;
        Var lobe = 0u;
        $if (draw >= w.diffuse) {
            lobe = 1u;
        };
        $if (draw >= w.diffuse + w.back) {
            lobe = 2u;
        };
        $if (draw >= w.diffuse + w.back + w.reflection) {
            lobe = 3u;
        };
        $if (draw >= w.diffuse + w.back + w.reflection + w.transmission) {
            lobe = 4u;
        };
        Var incoming = Float3{0.f};
        Var valid = false, delta = false, transmission = false;
        $if (lobe < 2u) {
            incoming = cosine_hemisphere(u, v);
            $if (lobe == 1u) {
                incoming.z = -incoming.z;
                transmission = true;
            };
            valid = true;
        };
        $if (lobe == 2u) {
            $if (m.alpha == 0.f) {
                const auto wi = normalize_safe(basis.world(make_float3(-o.x, -o.y, co)), 1e-30f);
                $if (reflection_hemisphere(surface, wi)) {
                    result = specular_scatter(surface, wi, fresnel(m, co, eta), w.reflection / w.total,
                                              ScatterFlags::Reflection, mode);
                };
                delta = true;
            } $else {
                const auto a = axes(m);
                const auto h = ggx_visible_normal(o, a.x, a.y, u, v);
                incoming = h * (2.f * dot(o, h)) - o;
                valid = incoming.z > 1e-8f;
            };
        };
        $if (lobe == 3u) {
            transmission = true;
            $if (any(m.alpha == 0.f, eta == 1.f)) {
                Var wi = -surface.wo;
                Var transport_eta = 1.f;
                const auto sin2 = max(1.f - co * co, 0.f) / (eta * eta);
                $if (any(m.principled.thin, eta == 1.f, sin2 < 1.f)) {
                    $if (all(!m.principled.thin, eta != 1.f)) {
                        const auto ct = sqrt(max(1.f - sin2, 0.f));
                        wi = normalize_safe(
                            basis.world(o * (-1.f / eta) +
                                        make_float3(0.f, 0.f, dielectric_detail::refraction_offset(co, ct, eta))),
                            1e-30f);
                        transport_eta = eta;
                    };
                    $if (transmission_hemisphere(surface, wi)) {
                        const auto t = (1.f - m.principled.metallic) * m.principled.specular_transmission *
                                       (1.f - dielectric_fresnel(co, eta));
                        result = specular_scatter(
                            surface, wi, Float3{dielectric_detail::transport_weight(t, transport_eta, mode)},
                            w.transmission / w.total, ScatterFlags::Transmission, mode, transport_eta);
                    };
                };
                delta = true;
            } $else {
                const auto a = axes(m, true);
                const auto h = ggx_visible_normal(o, a.x, a.y, u, v);
                const auto om = dot(o, h);
                $if (m.principled.thin) {
                    const auto r = h * (2.f * om) - o;
                    incoming = make_float3(r.x, r.y, -r.z);
                    valid = incoming.z < -1e-8f;
                } $else {
                    const auto sin2 = max(1.f - om * om, 0.f) / (eta * eta);
                    $if (sin2 < 1.f) {
                        incoming =
                            o * (-1.f / eta) + h * dielectric_detail::refraction_offset(om, sqrt(1.f - sin2), eta);
                        valid = incoming.z < -1e-8f;
                    };
                };
            };
        };
        $if (lobe == 4u) {
            const auto a = coat_alpha(m), a2 = a * a;
            const auto sin2 = clamp((pow(a2, 1.f - u) - a2) / (1.f - a2), 0.f, 1.f);
            const auto ch = sqrt(1.f - sin2), sh = sqrt(sin2), phi = (2.f * pi) * v;
            const auto h = make_float3(sh * cos(phi), sh * sin(phi), ch);
            incoming = h * (2.f * dot(o, h)) - o;
            valid = all(dot(o, h) > 0.f, incoming.z > 1e-8f);
        };
        $if (all(valid, !delta)) {
            const auto wi = normalize_safe(basis.world(incoming), 1e-30f);
            const auto evaluation = evaluate_principled(m, surface, wi, mode);
            $if (transmission) {
                result = continuous_scatter(evaluation, surface, wi, ScatterFlags::Transmission);
                $if (all(!m.principled.thin, lobe == 3u)) {
                    result.eta = eta;
                };
            } $else {
                result = continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection);
            };
        };
    };
    return result;
}
} // namespace sowilo::dsl
