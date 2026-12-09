#pragma once
#include "surface/dielectric.hpp"
#include "surface/diffuse_transmission.hpp"

namespace sowilo::dsl {
namespace dielectric_diffuse_detail {
inline Float glass_probability(const BsdfParameters &m) { return 1.f / (1.f + maximum_component(m.transmittance)); }

inline BsdfParameters diffuse_lobe(const BsdfParameters &m) {
    Var<sowilo::BsdfParameters> diffuse{m};
    diffuse.color.store(runes::float3{});
    return diffuse.load();
}
} // namespace dielectric_diffuse_detail

inline Evaluation evaluate_dielectric_diffuse_transmission(const BsdfParameters &m, const Surface &surface, V3 wi,
                                                           TransportMode mode) {
    const auto glass = evaluate_dielectric(m, surface, wi, mode);
    const auto diffuse = evaluate_diffuse_transmission(dielectric_diffuse_detail::diffuse_lobe(m), surface, wi, mode);
    const auto p = dielectric_diffuse_detail::glass_probability(m);
    return {glass.f + diffuse.f, solid_angle_pdf(p * glass.pdf.value + (1.f - p) * diffuse.pdf.value)};
}

inline Scatter sample_dielectric_diffuse_transmission(const BsdfParameters &m, const Surface &surface, F component,
                                                       F u, F v, TransportMode mode) {
    Var<sowilo::Scatter> result{null_scatter()};
    const auto p = dielectric_diffuse_detail::glass_probability(m);
    if_else(component < p,
            [&] { result.store(sample_dielectric(m, surface, component / p, u, v, mode)); },
            [&] {
                result.store(sample_diffuse_transmission(dielectric_diffuse_detail::diffuse_lobe(m), surface,
                                                        Float{.5f}, u, v, mode));
            });
    const auto sample = result.load();
    if_(has_measure(sample.pdf, PdfMeasure::Discrete), [&] {
        result.weight.store(scale(sample.weight, 1.f / p));
        result.pdf.store(discrete_pdf(p * sample.pdf.value));
    });
    if_(has_measure(sample.pdf, PdfMeasure::SolidAngle), [&] {
        const auto eval = evaluate_dielectric_diffuse_transmission(m, surface, sample.wi, mode);
        if_else(has_measure(eval.pdf, PdfMeasure::SolidAngle),
                [&] {
                    const auto cosine = absolute(dot3(surface.ns, sample.wi));
                    result.weight.store(scale(eval.f, cosine / eval.pdf.value));
                    result.pdf.store(eval.pdf);
                },
                [&] { result.store(null_scatter()); });
    });
    return result.load();
}
} // namespace sowilo::dsl
