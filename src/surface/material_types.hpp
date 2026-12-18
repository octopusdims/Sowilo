#pragma once

#include "texture/program_types.hpp"
#include "surface/principled_parameters.hpp"

namespace sowilo {
// Common optical coefficients are read together when preparing a BSDF.
// Conductor eta/k retain their established color/absorption interpretation.
struct MaterialCoefficients {
    runes::float3 color{}, absorption{};
    float alpha{}, eta{}, thickness{};
    std::uint32_t kind{};
    runes::float2 film{};
};

struct MaterialTextures {
    TextureProgram color{}, roughness{};
    std::uint32_t checker{~0u}, image{~0u};
    bool remap_roughness{true};
};

struct MaterialAxes {
    runes::float2 roughness{-1.f, -1.f};
    TextureProgram u{}, v{};
};

struct MaterialMapping {
    TextureProgram normal{}, bump{};
    bool object_space{};
};

struct MaterialTransmission {
    runes::float3 color{};
    float scale{1.f};
    TextureProgram texture{};
};

struct MaterialMix {
    std::uint32_t first{}, second{};
    float amount{};
    TextureProgram texture{};
};

struct MaterialSpectra {
    // Each pair gives the offset and count in the shared knot buffer.
    runes::uint2 color{}, transmittance{}, eta{}, k{};
    float dispersion{};
    bool conductor_reflectance{};
};
struct MaterialPrincipled {
    PrincipledParameters parameters{};
    TextureProgram metallic{}, specular_tint{}, anisotropy{}, clearcoat{}, clearcoat_gloss{}, sheen{}, sheen_tint{}, specular_transmission{}, diffuse_transmission{}, flatness{};
};
inline constexpr std::array principled_program_members{
    &MaterialPrincipled::metallic,
    &MaterialPrincipled::specular_tint,
    &MaterialPrincipled::anisotropy,
    &MaterialPrincipled::clearcoat,
    &MaterialPrincipled::clearcoat_gloss,
    &MaterialPrincipled::sheen,
    &MaterialPrincipled::sheen_tint,
    &MaterialPrincipled::specular_transmission,
    &MaterialPrincipled::diffuse_transmission,
    &MaterialPrincipled::flatness};
} // namespace sowilo

RUNES_STRUCT(sowilo::MaterialCoefficients, color, absorption, alpha, eta, thickness, kind, film);
RUNES_STRUCT(sowilo::MaterialTextures, color, roughness, checker, image, remap_roughness);
RUNES_STRUCT(sowilo::MaterialAxes, roughness, u, v);
RUNES_STRUCT(sowilo::MaterialMapping, normal, bump, object_space);
RUNES_STRUCT(sowilo::MaterialTransmission, color, scale, texture);
RUNES_STRUCT(sowilo::MaterialMix, first, second, amount, texture);
RUNES_STRUCT(sowilo::MaterialSpectra, color, transmittance, eta, k, dispersion, conductor_reflectance);
RUNES_STRUCT(sowilo::MaterialPrincipled, parameters, metallic, specular_tint, anisotropy, clearcoat, clearcoat_gloss, sheen, sheen_tint, specular_transmission, diffuse_transmission, flatness);
