#pragma once
#include "surface/dielectric.hpp"
#include "core/warp.hpp"
#include <numbers>

namespace sowilo::dsl {
namespace principled_detail {
inline Float schlick_weight(F cosine) {
    const auto a = clamp(1.f - cosine, 0.f, 1.f), a2 = a * a;
    return a2 * a2 * a;
}
inline Float3 tint(V3 color) {
    const auto y = .3f * extract<0>(color) + .6f * extract<1>(color) + .1f * extract<2>(color);
    Var<runes::float3> result{splat(Float{1.f})};
    if_(y > 0.f, [&] { result = scale(color, 1.f / y); });
    return result.load();
}
inline Float3 mix_color(V3 a, V3 b, F t) { return scale(a, 1.f - t) + scale(b, t); }
inline Float3 schlick(V3 r0, F cosine) {
    return r0 + scale(splat(Float{1.f}) - r0, schlick_weight(cosine));
}
inline Frame frame(const Surface &surface, const BsdfParameters &m) {
    auto result = shading_frame(surface);
    if_(m.principled.anisotropy > 0.f, [&] {
        const auto tangent = surface.dpdu - scale(result.normal, dot3(surface.dpdu, result.normal));
        if_(dot3(tangent, tangent) > 1e-20f, [&] {
            result.tangent = normalized(tangent);
            result.bitangent = cross3(result.normal, result.tangent.load());
        });
    });
    return result;
}
inline Float2 axes(const BsdfParameters &m, bool transmission = false) {
    Var<float> alpha = m.alpha;
    if (transmission)
        if_(m.principled.thin, [&] {
            const auto scale = .65f * m.eta - .35f;
            alpha = alpha.load() * scale * scale;
        });
    const auto aspect = sqrt(1.f - .9f * m.principled.anisotropy);
    return make_float2(maximum(alpha.load() / aspect, 1e-6f), maximum(alpha.load() * aspect, 1e-6f));
}
inline Float g1(V3 w, V2 axes) { return 1.f / (1.f + ggx_lambda(w, extract<0>(axes), extract<1>(axes))); }
inline Float distribution(V3 h, V2 axes) { return ggx_D(h, extract<0>(axes), extract<1>(axes)); }
inline Float relative_eta(const BsdfParameters &m, const Surface &surface) {
    Var<float> eta{m.eta};
    if_(!m.principled.thin & (dot3(surface.wo, surface.ng) < 0.f), [&] { eta = 1.f / m.eta; });
    return eta.load();
}
inline Float3 fresnel(const BsdfParameters &m, F cosine, F eta) {
    const auto p = m.principled;
    const auto f = dielectric_fresnel(cosine, eta);
    const auto ratio = (eta - 1.f) / (eta + 1.f);
    const auto tinted = schlick(scale(tint(m.color), ratio * ratio), cosine);
    const auto dielectric = mix_color(splat(f), tinted, p.specular_tint * (1.f - p.specular_transmission));
    return mix_color(dielectric, schlick(m.color, cosine), p.metallic);
}
inline Float coat_alpha(const BsdfParameters &m) { return .1f * (1.f - m.principled.clearcoat_gloss) + .001f * m.principled.clearcoat_gloss; }
inline Float gtr1(V3 h, F alpha) {
    const auto a2 = alpha * alpha;
    // Preserve sin(theta)^2 directly: subtracting cos(theta)^2 from one
    // loses the narrow alpha=0.001 clearcoat peak in single precision.
    const auto x = extract<0>(h), y = extract<1>(h), z = extract<2>(h);
    return (a2 - 1.f) / (pi * (std::numbers::ln2_v<float> * log2(a2)) * (x * x + y * y + a2 * z * z));
}
struct Weights { Float diffuse, back, reflection, transmission, coat, total; };
inline Weights weights(const BsdfParameters &m) {
    const auto p = m.principled;
    const auto diffuse = (1.f - p.metallic) * (1.f - p.specular_transmission);
    Var<float> dt{0.f};
    if_(p.thin, [&] { dt = .5f * p.diffuse_transmission; });
    // Nonzero support includes microsurface retroreflection and sheen even
    // when all Lambertian energy has been moved to the back side.
    const auto front = diffuse * (1.f - dt.load() + sqrt(m.alpha) + p.sheen);
    const auto back = diffuse * dt.load();
    const auto transmission = (1.f - p.metallic) * p.specular_transmission;
    const auto coat = .25f * p.clearcoat;
    return {front, back, Float{1.f}, transmission, coat, front + back + 1.f + transmission + coat};
}
} // namespace principled_detail

// Surface form of Burley 2015 (zero subsurface distance). Smith masking is
// separable, the metallic Fresnel is Schlick, and the dielectric uses exact
// Fresnel except for the authored artistic specular tint. Clearcoat remains
// the original GTR1 lobe. These additive lobes are not globally energy-clamped.
inline Evaluation evaluate_principled(const BsdfParameters &m, const Surface &surface, V3 wi,
                                      TransportMode mode = TransportMode::Radiance) {
    using namespace principled_detail;
    const auto basis = frame(surface, m);
    const auto o = basis.local(surface.wo), i = basis.local(wi);
    const auto co = extract<2>(o), ci = extract<2>(i);
    const auto w = weights(m);
    const auto p = m.principled;
    const auto eta = relative_eta(m, surface);
    const auto ax = axes(m);
    Var<runes::float3> f{runes::float3{}};
    Var<float> pdf{0.f};
    if_((co > 1e-8f) & (absolute(ci) > 1e-8f), [&] {
        const auto diffuse_weight = (1.f - p.metallic) * (1.f - p.specular_transmission);
        if_((ci > 0.f) & reflection_hemisphere(surface, wi), [&] {
            const auto h = normalized(o + i);
            const auto om = maximum(dot3(o, h), 1e-8f);
            const auto fl = schlick_weight(ci), fv = schlick_weight(co);
            const auto rr = 2.f * sqrt(m.alpha) * om * om;
            const auto retro = rr * (fl + fv + fl * fv * (rr - 1.f));
            Var<float> dt{0.f}, shape{1.f};
            if_(p.thin, [&] {
                dt = .5f * p.diffuse_transmission;
                const auto fss90 = sqrt(m.alpha) * om * om;
                const auto fss = (1.f + (fss90 - 1.f) * fl) * (1.f + (fss90 - 1.f) * fv);
                const auto ss = 1.25f * (fss * (1.f / (ci + co) - .5f) + .5f);
                shape = 1.f - p.flatness + p.flatness * ss;
            });
            const auto lambert = (1.f - dt.load()) * shape.load() * (1.f - .5f * fl) * (1.f - .5f * fv);
            const auto sheen = scale(mix_color(splat(Float{1.f}), tint(m.color), p.sheen_tint), p.sheen * schlick_weight(om));
            f = scale(scale(m.color, (lambert + retro) / pi) + sheen, diffuse_weight);
            pdf = w.diffuse * ci / pi;
            if_(m.alpha > 0.f, [&] {
                const auto d = distribution(h, ax), go = g1(o, ax), gi = g1(i, ax);
                f = f.load() + scale(fresnel(m, om, eta), d * go * gi / (4.f * co * ci));
                pdf = pdf.load() + w.reflection * d * go / (4.f * co);
            });
            const auto d = gtr1(h, coat_alpha(m));
            const auto coat_f = .04f + .96f * schlick_weight(om);
            const Float2 coat_axes{runes::float2{.25f, .25f}};
            f = f.load() + splat(.25f * p.clearcoat * d * coat_f * g1(o, coat_axes) * g1(i, coat_axes) / (4.f * co * ci));
            pdf = pdf.load() + w.coat * d * extract<2>(h) / (4.f * om);
        });
        if_((ci < 0.f) & transmission_hemisphere(surface, wi), [&] {
            const auto ai = -ci;
            f = scale(m.color, w.back / pi);
            pdf = w.back * ai / pi;
            if_((m.alpha > 0.f) & (eta != 1.f), [&] {
                if_else(p.thin, [&] {
                    const auto reflected = make_float3(extract<0>(i), extract<1>(i), ai);
                    const auto h = normalized(o + reflected);
                    const auto om = maximum(dot3(o, h), 1e-8f);
                    const auto at = axes(m, true);
                    const auto d = distribution(h, at), go = g1(o, at);
                    const auto t = (1.f - p.metallic) * p.specular_transmission * (1.f - dielectric_fresnel(om, eta));
                    f = f.load() + splat(t * d * go * g1(reflected, at) / (4.f * co * ai));
                    pdf = pdf.load() + w.transmission * d * go / (4.f * co);
                }, [&] {
                    const auto sum = o + scale(i, eta);
                    if_(dot3(sum, sum) > 1e-20f, [&] {
                        Var<runes::float3> h{normalized(sum)};
                        if_(extract<2>(h.load()) < 0.f, [&] { h = -h.load(); });
                        const auto om = dot3(o, h.load()), im = dot3(i, h.load());
                        if_((om > 0.f) & (im < 0.f), [&] {
                            const auto offset = dielectric_detail::refraction_offset(om, -im, eta);
                            const auto normal_pdf = distribution(h.load(), ax) * g1(o, ax) * om / co;
                            const auto transmission_pdf = normal_pdf * (-im) / (offset * offset);
                            const auto t = (1.f - p.metallic) * p.specular_transmission * (1.f - dielectric_fresnel(om, eta));
                            const auto ft = dielectric_detail::transport_weight(t * transmission_pdf * g1(i, ax) / ai, eta, mode);
                            f = f.load() + splat(ft);
                            pdf = pdf.load() + w.transmission * transmission_pdf;
                        });
                    });
                });
            });
        });
    });
    return {scale(f.load(), shading_correction(surface, wi, mode)), solid_angle_pdf(pdf.load() / w.total)};
}

inline Scatter sample_principled(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                                 TransportMode mode = TransportMode::Radiance) {
    using namespace principled_detail;
    const auto basis = frame(surface, m);
    const auto w = weights(m);
    const auto o = basis.local(surface.wo);
    const auto co = extract<2>(o), eta = relative_eta(m, surface);
    Var<sowilo::Scatter> result{null_scatter()};
    if_(co > 1e-8f, [&] {
        const auto draw = component * w.total;
        Var<unsigned> lobe{0u};
        if_(draw >= w.diffuse, [&] { lobe = 1u; });
        if_(draw >= w.diffuse + w.back, [&] { lobe = 2u; });
        if_(draw >= w.diffuse + w.back + w.reflection, [&] { lobe = 3u; });
        if_(draw >= w.diffuse + w.back + w.reflection + w.transmission, [&] { lobe = 4u; });
        Var<runes::float3> incoming{runes::float3{}};
        Var<bool> valid{false}, delta{false}, transmission{false};
        if_(lobe.load() < 2u, [&] {
            incoming = cosine_hemisphere(u, v);
            if_(lobe.load() == 1u, [&] {
                incoming = make_float3(extract<0>(incoming.load()), extract<1>(incoming.load()), -extract<2>(incoming.load()));
                transmission = true;
            });
            valid = true;
        });
        if_(lobe.load() == 2u, [&] {
            if_else(m.alpha == 0.f, [&] {
                const auto wi = normalized(basis.world(make_float3(-extract<0>(o), -extract<1>(o), co)));
                if_(reflection_hemisphere(surface, wi), [&] {
                    result = discrete_scatter(wi, fresnel(m, co, eta), w.reflection / w.total, ScatterFlags::Reflection);
                });
                delta = true;
            }, [&] {
                const auto a = axes(m);
                const auto h = ggx_visible_normal(o, extract<0>(a), extract<1>(a), u, v);
                incoming = scale(h, 2.f * dot3(o, h)) - o;
                valid = extract<2>(incoming.load()) > 1e-8f;
            });
        });
        if_(lobe.load() == 3u, [&] {
            transmission = true;
            if_else((m.alpha == 0.f) | (eta == 1.f), [&] {
                Var<runes::float3> wi{-surface.wo};
                Var<float> transport_eta{1.f};
                const auto sin2 = maximum(1.f - co * co, 0.f) / (eta * eta);
                if_(m.principled.thin | (sin2 < 1.f), [&] {
                    if_(!m.principled.thin & (eta != 1.f), [&] {
                        const auto ct = sqrt(maximum(1.f - sin2, 0.f));
                        wi = normalized(basis.world(scale(o, -1.f / eta) +
                            make_float3(Float{0.f}, Float{0.f}, dielectric_detail::refraction_offset(co, ct, eta))));
                        transport_eta = eta;
                    });
                    if_(transmission_hemisphere(surface, wi.load()), [&] {
                        const auto t = (1.f - m.principled.metallic) * m.principled.specular_transmission *
                                       (1.f - dielectric_fresnel(co, eta));
                        result = discrete_scatter(wi.load(), splat(dielectric_detail::transport_weight(t, transport_eta.load(), mode)),
                                                  w.transmission / w.total, ScatterFlags::Transmission, transport_eta.load());
                    });
                });
                delta = true;
            }, [&] {
                const auto a = axes(m, true);
                const auto h = ggx_visible_normal(o, extract<0>(a), extract<1>(a), u, v);
                const auto om = dot3(o, h);
                if_else(m.principled.thin, [&] {
                    const auto r = scale(h, 2.f * om) - o;
                    incoming = make_float3(extract<0>(r), extract<1>(r), -extract<2>(r));
                    valid = extract<2>(incoming.load()) < -1e-8f;
                }, [&] {
                    const auto sin2 = maximum(1.f - om * om, 0.f) / (eta * eta);
                    if_(sin2 < 1.f, [&] {
                        incoming = scale(o, -1.f / eta) + scale(h, dielectric_detail::refraction_offset(om, sqrt(1.f - sin2), eta));
                        valid = extract<2>(incoming.load()) < -1e-8f;
                    });
                });
            });
        });
        if_(lobe.load() == 4u, [&] {
            const auto a = coat_alpha(m), a2 = a * a;
            const auto sin2 = clamp((pow(a2, 1.f - u) - a2) / (1.f - a2), 0.f, 1.f);
            const auto ch = sqrt(1.f - sin2), sh = sqrt(sin2), phi = (2.f * pi) * v;
            const auto h = make_float3(sh * cos(phi), sh * sin(phi), ch);
            incoming = scale(h, 2.f * dot3(o, h)) - o;
            valid = (dot3(o, h) > 0.f) & (extract<2>(incoming.load()) > 1e-8f);
        });
        if_(valid.load() & !delta.load(), [&] {
            const auto wi = normalized(basis.world(incoming.load()));
            const auto evaluation = evaluate_principled(m, surface, wi, mode);
            if_else(transmission.load(), [&] {
                result = continuous_scatter(evaluation, surface, wi, ScatterFlags::Transmission);
                if_(!m.principled.thin & (lobe.load() == 3u), [&] { result.eta = eta; });
            }, [&] { result = continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection); });
        });
    });
    return result.load();
}
} // namespace sowilo::dsl
