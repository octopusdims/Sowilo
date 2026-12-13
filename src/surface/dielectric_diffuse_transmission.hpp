#pragma once
#include "core/shader.hpp"
#include "surface/dielectric.hpp"
#include "surface/diffuse_transmission.hpp"

namespace sowilo::dsl {
namespace dielectric_diffuse_detail {
inline Float glass_probability(const BsdfParameters &m) { return 1.f / (1.f + maximum_component(m.transmittance)); }

inline BsdfParameters diffuse_lobe(const BsdfParameters &m) {
    Var diffuse = m;
    diffuse.color = runes::float3{};
    return diffuse;
}
} // namespace dielectric_diffuse_detail

inline Evaluation evaluate_dielectric_diffuse_transmission(const BsdfParameters &m, const Surface &surface, Float3 wi,
                                                           TransportMode mode) {
    const auto glass = evaluate_dielectric(m, surface, wi, mode);
    const auto diffuse = evaluate_diffuse_transmission(dielectric_diffuse_detail::diffuse_lobe(m), surface, wi, mode);
    const auto p = dielectric_diffuse_detail::glass_probability(m);
    return {glass.f + diffuse.f, solid_angle_pdf(p * glass.pdf.value + (1.f - p) * diffuse.pdf.value)};
}

inline Scatter sample_dielectric_diffuse_transmission(const BsdfParameters &m, const Surface &surface, Float component,
                                                      Float u, Float v, TransportMode mode) {
    Var result = null_scatter();
    const auto p = dielectric_diffuse_detail::glass_probability(m);
    $if (component < p) {
        result = sample_dielectric(m, surface, component / p, u, v, mode);
    } $else {
        result =
            sample_diffuse_transmission(dielectric_diffuse_detail::diffuse_lobe(m), surface, Float{.5f}, u, v, mode);
    };
    const auto sample = def(result);
    $if (has_measure(sample.pdf, PdfMeasure::Discrete)) {
        result.weight = sample.weight * (1.f / p);
        result.pdf = discrete_pdf(p * sample.pdf.value);
    };
    $if (has_measure(sample.pdf, PdfMeasure::SolidAngle)) {
        const auto eval = evaluate_dielectric_diffuse_transmission(m, surface, sample.wi, mode);
        $if (has_measure(eval.pdf, PdfMeasure::SolidAngle)) {
            const auto cosine = absolute(dot3(surface.ns, sample.wi));
            result.weight = eval.f * (cosine / eval.pdf.value);
            result.pdf = eval.pdf;
        } $else {
            result = null_scatter();
        };
    };
    return result;
}
} // namespace sowilo::dsl
