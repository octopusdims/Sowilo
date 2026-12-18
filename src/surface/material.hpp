#pragma once

#include "core/math.hpp"
#include "core/spectral_curve.hpp"
#include "surface/material_kind.hpp"
#include "surface/principled_parameters.hpp"
#include "texture/graph.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

namespace sowilo {

inline constexpr float dielectric_d_line_nm = 587.56f;

struct MaterialSlab {
    float thickness{};
    Vec3 albedo{};
    float g{};
};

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
    std::optional<ColorTextureRef> color_texture;
    std::optional<FloatTextureRef> roughness_texture;
    // Stochastic cutout coverage in [0,1]; instances may override with their own.
    std::optional<FloatTextureRef> alpha_texture;
    std::optional<ColorTextureRef> normal_texture;
    std::optional<FloatTextureRef> bump_texture;
    bool bump_object_space{};
    Vec3 transmittance{.25f, .25f, .25f};
    float diffuse_scale{1.f};
    std::optional<ColorTextureRef> transmittance_texture;
    float substrate_roughness{.1f};
    Vec3 layer_albedo{};
    float phase_g{};
    bool conductor_reflectance{};
    std::optional<float> u_roughness, v_roughness;
    std::optional<FloatTextureRef> u_roughness_texture, v_roughness_texture;
    std::uint32_t first_material{}, second_material{};
    float mix_amount{.5f};
    std::optional<FloatTextureRef> mix_texture;
    std::vector<std::uint32_t> interfaces;
    std::vector<MaterialSlab> slabs;
    std::optional<SpectralCurve> color_spectrum, transmittance_spectrum, eta_spectrum, k_spectrum;
    std::optional<float> abbe_number;
    PrincipledParameters principled;
    std::array<std::optional<FloatTextureRef>, principled_scalar_names.size()> principled_textures;

    // Single lossless dielectric film on a conductor, relative to the incident medium.
    float film_ior{1.5f}, film_thickness_nm{};

    [[nodiscard]] bool has_spectral_input() const {
        return color_spectrum || transmittance_spectrum || eta_spectrum || k_spectrum || abbe_number;
    }
};

} // namespace sowilo
