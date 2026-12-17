#pragma once
#include "core/shader.hpp"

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
    Var measure = s.event_measure;
    $if (measure == static_cast<unsigned>(PdfMeasure::None)) {
        measure = s.pdf.measure;
    };
    return measure;
}
inline Bool is_delta(const Scatter &s) { return scatter_measure(s) == static_cast<unsigned>(PdfMeasure::Discrete); }

template <class Result> inline Pdf mis_pdf(const Result &s) {
    Var result = s.pdf;
    $if (s.mis_density.measure != static_cast<unsigned>(PdfMeasure::None)) {
        result = s.mis_density;
    };
    return result;
}

inline Bool transmits(const Scatter &s) {
    return (s.flags & static_cast<std::uint32_t>(ScatterFlags::Transmission)) != 0u;
}

inline Bool valid_scatter_pdf(const Scatter &s, const Pdf &density) {
    const auto measure = scatter_measure(s);
    return all(any(measure == static_cast<unsigned>(PdfMeasure::Discrete),
                   measure == static_cast<unsigned>(PdfMeasure::SolidAngle)),
               density.value > 0.f, isfinite(density.value));
}

inline Bool valid_scatter_pdf(const Scatter &s) { return valid_scatter_pdf(s, mis_pdf(s)); }

inline Scatter null_scatter() { return {}; }

// The evaluation PDF includes all continuous proposal-selection probabilities.
inline Scatter continuous_scatter(const Evaluation &evaluation, const Surface &surface, Float3 wi, ScatterFlags flags) {
    Var result = null_scatter();
    $if (has_measure(evaluation.pdf, PdfMeasure::SolidAngle)) {
        result = Scatter{wi, evaluation.f * (abs(dot(surface.ns, wi)) / evaluation.pdf.value),
                         evaluation.pdf, static_cast<std::uint32_t>(flags)};
    };
    return result;
}

// coefficient is the integrated delta contribution (e.g. Fresnel reflectance),
// including transport-mode correction but excluding the branch probability.
// eta is eta_t/eta_i for the sampled path; leave 1 for reflection.
inline Scatter discrete_scatter(Float3 wi, Float3 coefficient, Float probability, ScatterFlags flags, Float eta) {
    Var result = null_scatter();
    const auto pdf = discrete_pdf(probability);
    $if (all(has_measure(pdf, PdfMeasure::Discrete), probability <= 1.f)) {
        result = Scatter{wi, coefficient * (1.f / probability), pdf, static_cast<std::uint32_t>(flags), eta};
    };
    return result;
}
inline Scatter discrete_scatter(Float3 wi, Float3 coefficient, Float probability, ScatterFlags flags) {
    return discrete_scatter(wi, coefficient, probability, flags, 1.f);
}

enum class TransportMode { Radiance, Importance };

// Reflection must remain on the same side of the actual triangle. A tilted
// shading normal can otherwise turn a reflection into geometric transmission.
inline Bool reflection_hemisphere(const Surface &surface, Float3 wi) {
    const auto outgoing = dot(surface.ng, surface.wo);
    const auto incoming = dot(surface.ng, wi);
    return any(all(outgoing > 0.f, incoming > 0.f), all(outgoing < 0.f, incoming < 0.f));
}

// Transmission must cross the actual triangle.
// A tilted shading normal can otherwise turn a transmission into geometric reflection.
inline Bool transmission_hemisphere(const Surface &surface, Float3 wi) {
    const auto outgoing = dot(surface.ng, surface.wo);
    const auto incoming = dot(surface.ng, wi);
    return any(all(outgoing > 0.f, incoming < 0.f), all(outgoing < 0.f, incoming > 0.f));
}

// Matte and plastic are isotropic and two-sided. The geometric and shading
// normals remain unmodified for the transport correction below.
inline Frame shading_frame(const Surface &surface) {
    Var normal = surface.ns;
    $if (dot(normal, surface.wo) < 0.f) {
        normal = -normal;
    };
    return Frame{normal};
}

inline Frame microfacet_frame(const Surface &surface, const BsdfParameters &m) {
    auto frame = shading_frame(surface);
    $if (all(m.alpha_v >= 0.f, m.alpha_v != m.alpha)) {
        const auto tangent = surface.dpdu - frame.normal * dot(surface.dpdu, frame.normal);
        $if (dot(tangent, tangent) > 1e-20f) {
            frame.tangent = normalize_safe(tangent, 1e-30f);
            frame.bitangent = cross(frame.normal, frame.tangent);
        };
    };
    return frame;
}
inline Float alpha_y(const BsdfParameters &m) {
    Var result = m.alpha;
    $if (m.alpha_v >= 0.f) {
        result = m.alpha_v;
    };
    return result;
}

// Evaluation and sampling already use |ns.wi|. Only the adjoint needs a
// change of projected measure (Veach, ch. 5). With Q(w) = |ns.w| / |ng.w|,
// f_R(wo, wi) Q(wi) = f_I(wi, wo) Q(wo), apart from refraction's eta factor.
inline Float shading_correction(const Surface &surface, Float3 wi, TransportMode mode = TransportMode::Radiance) {
    if (mode == TransportMode::Radiance) return 1.f;
    auto wo_ng = abs(dot(surface.wo, surface.ng));
    auto wi_ng = abs(dot(wi, surface.ng));
    auto wo_ns = abs(dot(surface.wo, surface.ns));
    auto wi_ns = abs(dot(wi, surface.ns));
    Var result = 0.f;
    $if (all(wo_ng > 0.f, wi_ng > 0.f, wo_ns > 0.f, wi_ns > 0.f)) {
        result = (wo_ns * wi_ng) / (wi_ns * wo_ng);
    };
    return result;
}

// Delta lobes bypass evaluation. Apply the same adjoint factor to their
// integrated coefficient, never to the probability of choosing the lobe.
inline Scatter specular_scatter(const Surface &surface, Float3 wi, Float3 coefficient, Float probability,
                                ScatterFlags flags, TransportMode mode, Float eta = 1.f) {
    return discrete_scatter(wi, coefficient * shading_correction(surface, wi, mode), probability, flags, eta);
}

} // namespace sowilo::dsl
