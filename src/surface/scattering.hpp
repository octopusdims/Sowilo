#pragma once

#include "core/dsl_math.hpp"
#include "core/pdf.hpp"
#include "surface/scattering_types.hpp"

namespace sowilo::dsl {

using Surface = Value<sowilo::Surface>;
using BsdfParameters = Value<sowilo::BsdfParameters>;
using Evaluation = Value<sowilo::Evaluation>;
using Scatter = Value<sowilo::Scatter>;

enum class ScatterFlags : std::uint32_t {
    None = 0,
    Reflection = 1u << 0,
    Transmission = 1u << 1,
};

constexpr ScatterFlags operator|(ScatterFlags a, ScatterFlags b) {
    return static_cast<ScatterFlags>(static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));
}

inline UInt scatter_measure(const Scatter &s) {
    Var<std::uint32_t> measure = s.event_measure;
    if_(measure.load() == static_cast<unsigned>(PdfMeasure::None), [&] { measure = s.pdf.measure; });
    return measure.load();
}
inline Bool is_delta(const Scatter &s) { return scatter_measure(s) == static_cast<unsigned>(PdfMeasure::Discrete); }

template <class Result> inline Pdf mis_pdf(const Result &s) {
    Var<sowilo::Pdf> result = s.pdf;
    if_(s.mis_density.measure != static_cast<unsigned>(PdfMeasure::None), [&] { result = s.mis_density; });
    return result.load();
}

inline Bool transmits(const Scatter &s) {
    return (s.flags & static_cast<std::uint32_t>(ScatterFlags::Transmission)) != 0u;
}

inline Bool valid_scatter_pdf(const Scatter &s, const Pdf &density) {
    const auto measure = scatter_measure(s);
    return ((measure == static_cast<unsigned>(PdfMeasure::Discrete)) |
            (measure == static_cast<unsigned>(PdfMeasure::SolidAngle))) &
           (density.value > 0.f) & isfinite(density.value);
}

inline Bool valid_scatter_pdf(const Scatter &s) { return valid_scatter_pdf(s, mis_pdf(s)); }

inline Scatter null_scatter() { return {}; }

// The evaluation PDF includes all continuous proposal-selection probabilities.
inline Scatter continuous_scatter(const Evaluation &evaluation, const Surface &surface, V3 wi, ScatterFlags flags) {
    Var<sowilo::Scatter> result{null_scatter()};
    if_(has_measure(evaluation.pdf, PdfMeasure::SolidAngle), [&] {
        result.store(Scatter{wi, scale(evaluation.f, absolute(dot3(surface.ns, wi)) / evaluation.pdf.value),
                             evaluation.pdf, static_cast<std::uint32_t>(flags)});
    });
    return result.load();
}

// coefficient is the integrated delta contribution (e.g. Fresnel reflectance),
// including transport-mode correction but excluding the branch probability.
// eta is eta_t/eta_i for the sampled path; leave 1 for reflection.
inline Scatter discrete_scatter(V3 wi, V3 coefficient, F probability, ScatterFlags flags, F eta) {
    Var<sowilo::Scatter> result{null_scatter()};
    const auto pdf = discrete_pdf(probability);
    if_(has_measure(pdf, PdfMeasure::Discrete) & (probability <= 1.f), [&] {
        result.store(Scatter{wi, scale(coefficient, 1.f / probability), pdf, static_cast<std::uint32_t>(flags), eta});
    });
    return result.load();
}
inline Scatter discrete_scatter(V3 wi, V3 coefficient, F probability, ScatterFlags flags) {
    return discrete_scatter(wi, coefficient, probability, flags, Float{1.f});
}

enum class TransportMode { Radiance, Importance };

// Reflection must remain on the same side of the actual triangle. A tilted
// shading normal can otherwise turn a reflection into geometric transmission.
inline Bool reflection_hemisphere(const Surface &surface, V3 wi) {
    const auto outgoing = dot3(surface.ng, surface.wo);
    const auto incoming = dot3(surface.ng, wi);
    return ((outgoing > 0.f) & (incoming > 0.f)) | ((outgoing < 0.f) & (incoming < 0.f));
}

// Transmission must cross the actual triangle.
// A tilted shading normal can otherwise turn a transmission into geometric reflection.
inline Bool transmission_hemisphere(const Surface &surface, V3 wi) {
    const auto outgoing = dot3(surface.ng, surface.wo);
    const auto incoming = dot3(surface.ng, wi);
    return ((outgoing > 0.f) & (incoming < 0.f)) | ((outgoing < 0.f) & (incoming > 0.f));
}

// Matte and plastic are isotropic and two-sided. The geometric and shading
// normals remain unmodified for the transport correction below.
inline Frame shading_frame(const Surface &surface) {
    Var<runes::float3> normal = surface.ns;
    if_(dot3(normal.load(), surface.wo) < 0.f, [&] { normal.store(-normal.load()); });
    return Frame{normal.load()};
}

inline Frame microfacet_frame(const Surface &surface, const BsdfParameters &m) {
    auto frame = shading_frame(surface);
    if_((m.alpha_v >= 0.f) & (m.alpha_v != m.alpha), [&] {
        const auto tangent = surface.dpdu - scale(frame.normal, dot3(surface.dpdu, frame.normal));
        if_(dot3(tangent, tangent) > 1e-20f, [&] {
            frame.tangent.store(normalized(tangent));
            frame.bitangent.store(cross3(frame.normal, frame.tangent.load()));
        });
    });
    return frame;
}
inline Float alpha_y(const BsdfParameters &m) {
    Var<float> result = m.alpha;
    if_(m.alpha_v >= 0.f, [&] { result.store(m.alpha_v); });
    return result.load();
}

inline Float shading_correction(const Surface &surface, V3 wi, TransportMode mode = TransportMode::Radiance) {
    auto wo_ng = absolute(dot3(surface.wo, surface.ng));
    auto wi_ng = absolute(dot3(wi, surface.ng));
    auto wo_ns = absolute(dot3(surface.wo, surface.ns));
    auto wi_ns = absolute(dot3(wi, surface.ns));
    Var<float> result = 0.f;
    if_((wo_ng > 0.f) & (wi_ng > 0.f) & (wo_ns > 0.f) & (wi_ns > 0.f), [&] {
        if (mode == TransportMode::Importance) {
            result.store((wi_ns * wo_ng) / (wi_ng * wo_ns));
        } else {
            result.store((wo_ns * wi_ng) / (wi_ns * wo_ng));
        }
    });
    return result.load();
}

} // namespace sowilo::dsl
