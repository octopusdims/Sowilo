#pragma once

#include "core/dsl_math.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu {

struct Surface {
    Var<runes::float3> position;
    // Unit world-space normals and outgoing direction. These retain source
    // orientation; shading_frame performs the two-sided reflection orientation.
    Var<runes::float3> ng;
    Var<runes::float3> ns;
    Var<runes::float3> wo;
    Var<runes::float2> uv;
    Var<float> footprint_u;
    Var<float> footprint_v;
    Var<runes::float3> position_error = runes::float3{};
    Var<runes::float3> traversal_error = runes::float3{};
    Var<runes::float3> raw_ns = runes::float3{};
    // Independent stream for stochastic layered-BSDF evaluation, never derived
    // from the direction proposal used by the integrator's MIS estimator.
    Var<std::uint32_t> scattering_seed = 0u;
    // Shading derivatives in the source UV parameterization. Only reconstructed
    // for normal/bump maps or anisotropic materials; geometric normals remain unchanged.
    Var<runes::float3> dpdu = runes::float3{}, dpdv = runes::float3{};
    Var<runes::float3> dndu = runes::float3{}, dndv = runes::float3{};
    // Outgoing continuous-event cone at a manifold receiver. The sampled
    // BSDF direction does not change this circular footprint recurrence.
    Var<float> manifold_width = 0.f, manifold_spread = 0.f;
    Var<std::uint32_t> mapping_branch = 0u;
    void store(const Surface &other) {
        position.store(other.position.load());
        ng.store(other.ng.load());
        ns.store(other.ns.load());
        wo.store(other.wo.load());
        uv.store(other.uv.load());
        footprint_u.store(other.footprint_u.load());
        footprint_v.store(other.footprint_v.load());
        position_error.store(other.position_error.load());
        traversal_error.store(other.traversal_error.load());
        raw_ns.store(other.raw_ns.load());
        scattering_seed.store(other.scattering_seed.load());
        dpdu.store(other.dpdu.load());
        dpdv.store(other.dpdv.load());
        dndu.store(other.dndu.load());
        dndv.store(other.dndv.load());
        manifold_width.store(other.manifold_width.load());
        manifold_spread.store(other.manifold_spread.load());
        mapping_branch.store(other.mapping_branch.load());
    }
};

struct BsdfParameters {
    Var<std::uint32_t> kind; // MaterialKind tag.
    Var<runes::float3> color;
    Var<runes::float3> absorption;
    // Final mapped microfacet alpha, from host constants or evaluated textures.
    // Roughness remapping is already applied; smooth conductor keeps alpha=0.
    Var<float> alpha;
    Var<float> eta;
    Var<float> thickness;
    Var<runes::float3> transmittance = runes::float3{};
    Var<float> substrate_alpha = .1f;
    Var<runes::float3> layer_albedo = runes::float3{};
    Var<float> phase_g = 0.f;
    // Negative means isotropic, retaining legacy callers' alpha semantics.
    Var<float> alpha_v = -1.f;
    void store(const BsdfParameters &other) {
        kind.store(other.kind.load());
        color.store(other.color.load());
        absorption.store(other.absorption.load());
        alpha.store(other.alpha.load());
        eta.store(other.eta.load());
        thickness.store(other.thickness.load());
        transmittance.store(other.transmittance.load());
        substrate_alpha.store(other.substrate_alpha.load());
        layer_albedo.store(other.layer_albedo.load());
        phase_g.store(other.phase_g.load());
        alpha_v.store(other.alpha_v.load());
    }
};

struct Evaluation {
    Var<runes::float3> f; // Raw BSDF value, without cosine or sampling-probability division.
    PdfState pdf;         // Solid-angle density of the full proposal mixture.
    void store(const Evaluation &other) {
        f.store(other.f.load());
        pdf.store(other.pdf.load());
    }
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
    Var<runes::float3> wi;
    // Complete throughput multiplier, including the sampling probability and
    // any transport-mode correction. Never apply another cosine or PDF division.
    Var<runes::float3> weight;
    PdfState pdf;             // The measure alone distinguishes continuous and delta samples.
    Var<std::uint32_t> flags; // Reflection/transmission classification, independent of measure.
    // Relative IOR of the transmitted medium over the incident medium. Reflection
    // and opaque events keep 1 so Russian roulette can undo radiance-mode eta^2.
    Var<float> eta;
    void store(const Scatter &other) {
        wi.store(other.wi.load());
        weight.store(other.weight.load());
        pdf.store(other.pdf.load());
        flags.store(other.flags.load());
        eta.store(other.eta.load());
    }
};

inline Bool is_delta(const Scatter &s) { return has_measure(s.pdf.load(), PdfMeasure::Discrete); }

inline Bool transmits(const Scatter &s) {
    return (s.flags.load() & static_cast<std::uint32_t>(ScatterFlags::Transmission)) != 0u;
}

inline Bool valid_scatter_pdf(const Scatter &s) {
    return has_measure(s.pdf.load(), PdfMeasure::Discrete) | has_measure(s.pdf.load(), PdfMeasure::SolidAngle);
}

inline Scatter null_scatter() {
    return {Float3{runes::float3{}}, Float3{runes::float3{}}, solid_angle_pdf(Float{0.f}), UInt{0u}, Float{1.f}};
}

// The evaluation PDF includes all continuous proposal-selection probabilities.
inline Scatter continuous_scatter(const Evaluation &evaluation, const Surface &surface, V3 wi, ScatterFlags flags) {
    auto result = null_scatter();
    if_(has_measure(evaluation.pdf.load(), PdfMeasure::SolidAngle), [&] {
        result.wi.store(wi);
        result.weight.store(
            scale(evaluation.f.load(), absolute(dot3(surface.ns.load(), wi)) / evaluation.pdf.value.load()));
        result.pdf.store(evaluation.pdf.load());
        result.flags.store(static_cast<std::uint32_t>(flags));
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
        result.wi.store(wi);
        result.weight.store(scale(coefficient, 1.f / probability));
        result.pdf.store(pdf);
        result.flags.store(static_cast<std::uint32_t>(flags));
        result.eta.store(eta);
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
    const auto outgoing = dot3(surface.ng.load(), surface.wo.load());
    const auto incoming = dot3(surface.ng.load(), wi);
    return ((outgoing > 0.f) & (incoming > 0.f)) | ((outgoing < 0.f) & (incoming < 0.f));
}

// Transmission must cross the actual triangle.
// A tilted shading normal can otherwise turn a transmission into geometric reflection.
inline Bool transmission_hemisphere(const Surface &surface, V3 wi) {
    const auto outgoing = dot3(surface.ng.load(), surface.wo.load());
    const auto incoming = dot3(surface.ng.load(), wi);
    return ((outgoing > 0.f) & (incoming < 0.f)) | ((outgoing < 0.f) & (incoming > 0.f));
}

// Matte and plastic are isotropic and two-sided. The geometric and shading
// normals remain unmodified for the transport correction below.
inline Frame shading_frame(const Surface &surface) {
    Var<runes::float3> normal = surface.ns.load();
    if_(dot3(normal.load(), surface.wo.load()) < 0.f, [&] { normal.store(-normal.load()); });
    return Frame{normal.load()};
}

inline Frame microfacet_frame(const Surface &surface, const BsdfParameters &m) {
    auto frame = shading_frame(surface);
    if_((m.alpha_v.load() >= 0.f) & (m.alpha_v.load() != m.alpha.load()), [&] {
        const auto tangent = surface.dpdu.load() - scale(frame.normal, dot3(surface.dpdu.load(), frame.normal));
        if_(dot3(tangent, tangent) > 1e-20f, [&] {
            frame.tangent.store(normalized(tangent));
            frame.bitangent.store(cross3(frame.normal, frame.tangent.load()));
        });
    });
    return frame;
}
inline Float alpha_y(const BsdfParameters &m) {
    Var<float> result = m.alpha.load();
    if_(m.alpha_v.load() >= 0.f, [&] { result.store(m.alpha_v.load()); });
    return result.load();
}

inline Float shading_correction(const Surface &surface, V3 wi, TransportMode mode = TransportMode::Radiance) {
    auto wo_ng = absolute(dot3(surface.wo.load(), surface.ng.load()));
    auto wi_ng = absolute(dot3(wi, surface.ng.load()));
    auto wo_ns = absolute(dot3(surface.wo.load(), surface.ns.load()));
    auto wi_ns = absolute(dot3(wi, surface.ns.load()));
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

} // namespace sowilo::gpu
