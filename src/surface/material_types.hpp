#pragma once

#include "texture/program_types.hpp"

namespace sowilo {
// Common optical coefficients are read together when preparing a BSDF.
// Conductor eta/k retain their established color/absorption interpretation.
struct MaterialCoefficients {
    runes::float3 color{}, absorption{};
    float alpha{}, eta{}, thickness{};
    std::uint32_t kind{};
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
};

struct MaterialTransmission {
    runes::float3 color{};
    float scale{1.f};
    TextureProgram texture{};
};

struct MaterialLayer {
    runes::float3 albedo{};
    float phase_g{}, substrate_alpha{};
    bool substrate_reflectance{};
};

struct MaterialMix {
    std::uint32_t first{}, second{};
    float amount{};
    TextureProgram texture{};
};
} // namespace sowilo

RUNES_STRUCT(sowilo::MaterialCoefficients, color, absorption, alpha, eta, thickness, kind);
RUNES_STRUCT(sowilo::MaterialTextures, color, roughness, checker, image, remap_roughness);
RUNES_STRUCT(sowilo::MaterialAxes, roughness, u, v);
RUNES_STRUCT(sowilo::MaterialMapping, normal, bump);
RUNES_STRUCT(sowilo::MaterialTransmission, color, scale, texture);
RUNES_STRUCT(sowilo::MaterialLayer, albedo, phase_g, substrate_alpha, substrate_reflectance);
RUNES_STRUCT(sowilo::MaterialMix, first, second, amount, texture);
