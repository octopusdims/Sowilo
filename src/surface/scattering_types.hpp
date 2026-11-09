#pragma once

#include "core/pdf_types.hpp"
#include <runes/math/types.hpp>

namespace sowilo {
struct Surface {
    runes::float3 position{};
    // Unit world-space vectors retain source orientation; shading_frame handles
    // the two-sided reflection convention.
    runes::float3 ng{}; // Geometric normal, also defines medium boundaries.
    runes::float3 ns{}; // Shading normal after orientation and optional mapping.
    runes::float3 wo{}; // Outgoing direction toward the previous path vertex.
    runes::float2 uv{};
    float footprint_u{}; // Ray-cone width in source U coordinates.
    float footprint_v{}; // Ray-cone width in source V coordinates.
    runes::float3 position_error{};
    runes::float3 traversal_error{};
    runes::float3 raw_ns{}; // Source interpolated normal before orientation/mapping.
    // Independent layered-BSDF stream, never derived from the direction proposal
    // used by the integrator's MIS estimator.
    std::uint32_t scattering_seed{};
    // Source UV derivatives, reconstructed only for mapping or anisotropy;
    // they do not modify the geometric normal.
    runes::float3 dpdu{};
    runes::float3 dpdv{};
    runes::float3 dndu{};
    runes::float3 dndv{};
    std::uint32_t mapping_branch{};
};

struct BsdfParameters {
    std::uint32_t kind{}; // MaterialKind tag.
    runes::float3 color{};
    runes::float3 absorption{};
    // Mapped microfacet alpha; roughness remapping has already been applied.
    // Smooth conductors retain alpha == 0.
    float alpha{};
    float eta{};
    float thickness{};
    runes::float3 transmittance{};
    float substrate_alpha{.1f};
    runes::float3 layer_albedo{};
    float phase_g{};
    // Negative retains isotropic alpha semantics.
    float alpha_v{-1.f};
};

struct Evaluation {
    runes::float3 f{}; // Raw BSDF, without cosine or sampling-probability division.
    Pdf pdf{};         // Solid-angle density of the full proposal mixture.
    // Optional MIS-only proxy. Never use this field to divide a throughput.
    // Empty retains the exact-pdf convention of analytic BSDFs.
    Pdf mis_density{};
};

struct Scatter {
    runes::float3 wi{};
    // Complete throughput multiplier, including sampling and transport correction.
    // Never apply another cosine or PDF division.
    runes::float3 weight{};
    Pdf pdf{};             // Measure distinguishes continuous and delta samples.
    std::uint32_t flags{}; // Reflection/transmission classification.
    // eta_t/eta_i; reflection and opaque events keep 1 so Russian roulette can
    // undo the radiance-mode eta^2 correction.
    float eta{1.f};
    Pdf mis_density{};
    // Stochastic BSDFs need not expose a marginal PDF. Their event measure
    // remains explicit; analytic BSDFs inherit it from pdf when this is None.
    std::uint32_t event_measure{};
};
} // namespace sowilo

RUNES_STRUCT(sowilo::Surface, position, ng, ns, wo, uv, footprint_u, footprint_v, position_error, traversal_error,
             raw_ns, scattering_seed, dpdu, dpdv, dndu, dndv, mapping_branch);
RUNES_STRUCT(sowilo::BsdfParameters, kind, color, absorption, alpha, eta, thickness, transmittance, substrate_alpha,
             layer_albedo, phase_g, alpha_v);
RUNES_STRUCT(sowilo::Evaluation, f, pdf, mis_density);
RUNES_STRUCT(sowilo::Scatter, wi, weight, pdf, flags, eta, mis_density, event_measure);
