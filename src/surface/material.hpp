#pragma once

#include "core/math.hpp"
#include "texture/graph.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace sowilo {

enum class MaterialKind { Matte, Plastic, Conductor, Dielectric, CoatedDiffuse, DiffuseTransmission, CoatedConductor, Interface };
struct Material {
    std::string name;
    MaterialKind kind{MaterialKind::Matte};
    Vec3 color{.8f, .8f, .8f};
    Vec3 absorption{};
    Vec3 eta{1.f, 1.f, 1.f};
    Vec3 k{};
    float thickness{1.f};
    float roughness{.5f};
    float ior{1.5f};
    bool remap_roughness{true};
    std::optional<std::uint32_t> checker_index;
    std::optional<std::uint32_t> image_index;
    std::optional<ColorTextureRef> color_texture;
    std::optional<FloatTextureRef> roughness_texture;
    // Stochastic cutout coverage in [0,1]; instances may override with their own.
    std::optional<FloatTextureRef> alpha_texture;
    std::optional<ColorTextureRef> normal_texture;
    std::optional<FloatTextureRef> bump_texture;
    Vec3 transmittance{.25f,.25f,.25f};
    float diffuse_scale{1.f};
    std::optional<ColorTextureRef> transmittance_texture;
    float substrate_roughness{.1f};
    Vec3 layer_albedo{};
    float phase_g{};
    bool conductor_reflectance{};
};

} // namespace sowilo
