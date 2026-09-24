#pragma once

#include "core/dsl_math.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu {

struct Surface {
    Float3 position;
    // Unit world-space normals and outgoing direction. These retain source
    // orientation; shading_frame performs the two-sided reflection orientation.
    Float3 ng;
    Float3 ns;
    Float3 wo;
    Float2 uv;
    Float footprint_u;
    Float footprint_v;
    Float3 position_error = runes::float3{};
    Float3 traversal_error = runes::float3{};
    Float3 raw_ns = runes::float3{};
    // Independent stream for stochastic layered-BSDF evaluation, never derived
    // from the direction proposal used by the integrator's MIS estimator.
    UInt scattering_seed = 0u;
    // Shading derivatives in the source UV parameterization. Only reconstructed
    // for normal/bump maps or anisotropic materials; geometric normals remain unchanged.
    Float3 dpdu = runes::float3{}, dpdv = runes::float3{};
    Float3 dndu = runes::float3{}, dndv = runes::float3{};
};

struct BsdfParameters {
    UInt kind; // MaterialKind tag.
    Float3 color;
    Float3 absorption;
    // Final mapped microfacet alpha, from host constants or evaluated textures.
    // Roughness remapping is already applied; smooth conductor keeps alpha=0.
    Float alpha;
    Float eta;
    Float thickness;
    Float3 transmittance = runes::float3{};
    Float substrate_alpha = .1f;
    Float3 layer_albedo = runes::float3{};
    Float phase_g = 0.f;
    // Negative means isotropic, retaining legacy callers' alpha semantics.
    Float alpha_v = -1.f;
};

struct Evaluation {
    Float3 f; // Raw BSDF value, without cosine or sampling-probability division.
    Pdf pdf; // Solid-angle density of the full proposal mixture.
};

enum class ScatterFlags : std::uint32_t {
    None = 0,
    Reflection = 1u << 0,
    Transmission = 1u << 1,
};

constexpr ScatterFlags operator|(ScatterFlags a, ScatterFlags b) {
    return static_cast<ScatterFlags>(static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));
}

struct Scatter {
    Float3 wi;
    // Complete throughput multiplier, including the sampling probability and
    // any transport-mode correction. Never apply another cosine or PDF division.
    Float3 weight;
    Pdf pdf; // The measure alone distinguishes continuous and delta samples.
    UInt flags; // Reflection/transmission classification, independent of measure.
    // Relative IOR of the transmitted medium over the incident medium. Reflection
    // and opaque events keep 1 so Russian roulette can undo radiance-mode eta^2.
    Float eta;
};

inline Bool is_delta(const Scatter &s) {
    return has_measure(s.pdf, PdfMeasure::Discrete);
}

inline Bool transmits(const Scatter &s) {
    return (s.flags & static_cast<std::uint32_t>(ScatterFlags::Transmission)) != 0u;
}

inline Bool valid_scatter_pdf(const Scatter &s) {
    return has_measure(s.pdf, PdfMeasure::Discrete) |
           has_measure(s.pdf, PdfMeasure::SolidAngle);
}

inline Scatter null_scatter() {
    return {Float3{runes::float3{}}, Float3{runes::float3{}},
            solid_angle_pdf(Float{0.f}), UInt{0u}, Float{1.f}};
}

// The evaluation PDF includes all continuous proposal-selection probabilities.
inline Scatter continuous_scatter(const Evaluation &evaluation, const Surface &surface,
                                  V3 wi, ScatterFlags flags) {
    auto result = null_scatter();
    if_(has_measure(evaluation.pdf, PdfMeasure::SolidAngle), [&] {
        result.wi = wi;
        result.weight = scale(evaluation.f, absolute(dot3(surface.ns, wi)) / evaluation.pdf.value);
        result.pdf = evaluation.pdf;
        result.flags = static_cast<std::uint32_t>(flags);
    });
    return result;
}

// coefficient is the integrated delta contribution (e.g. Fresnel reflectance),
// including transport-mode correction but excluding the branch probability.
// eta is eta_t/eta_i for the sampled path; leave 1 for reflection.
inline Scatter discrete_scatter(V3 wi, V3 coefficient, F probability, ScatterFlags flags, F eta) {
    auto result = null_scatter();
    const auto pdf = discrete_pdf(probability);
    if_(has_measure(pdf, PdfMeasure::Discrete) & (probability <= 1.f), [&] {
        result.wi = wi;
        result.weight = scale(coefficient, 1.f / probability);
        result.pdf = pdf;
        result.flags = static_cast<std::uint32_t>(flags);
        result.eta = eta;
    });
    return result;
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
    Float3 normal = surface.ns;
    if_(dot3(normal, surface.wo) < 0.f, [&] { normal = -normal; });
    return Frame{normal};
}

inline Frame microfacet_frame(const Surface &surface, const BsdfParameters &m) {
    auto frame = shading_frame(surface);
    if_((m.alpha_v >= 0.f) & (m.alpha_v != m.alpha),[&] {
        const auto tangent = surface.dpdu-scale(frame.normal,dot3(surface.dpdu,frame.normal));
        if_(dot3(tangent,tangent)>1e-20f,[&] {
            frame.tangent = normalized(tangent);
            frame.bitangent = cross3(frame.normal,frame.tangent);
        });
    });
    return frame;
}
inline Float alpha_y(const BsdfParameters &m) {
    Float result = m.alpha;
    if_(m.alpha_v >= 0.f,[&] { result = m.alpha_v; });
    return result;
}

inline Float shading_correction(const Surface &surface, V3 wi, TransportMode mode = TransportMode::Radiance) {
    auto wo_ng = absolute(dot3(surface.wo, surface.ng));
    auto wi_ng = absolute(dot3(wi, surface.ng));
    auto wo_ns = absolute(dot3(surface.wo, surface.ns));
    auto wi_ns = absolute(dot3(wi, surface.ns));
    Float result = 0.f;
    if_((wo_ng > 0.f) & (wi_ng > 0.f) & (wo_ns > 0.f) & (wi_ns > 0.f), [&] {
        if (mode == TransportMode::Importance) {
            result = (wi_ns * wo_ng) / (wi_ng * wo_ns);
        } else {
            result = (wo_ns * wi_ng) / (wi_ns * wo_ng);
        }
    });
    return result;
}

} // namespace sowilo::gpu
