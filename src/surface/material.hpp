#pragma once

#include "core/math.hpp"
#include "surface/material_kind.hpp"
#include "texture/graph.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>

namespace sowilo {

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
};

// Keep the original 0 * infinity behavior for extreme optical thickness.
[[nodiscard]] inline bool zero_absorption_plastic(const Material &material) {
    return material.kind == MaterialKind::Plastic &&
           material.absorption[0] == 0.f && material.absorption[1] == 0.f &&
           material.absorption[2] == 0.f && material.thickness >= 0.f &&
           material.thickness <= std::numeric_limits<float>::max() / 4'000'000.f;
}

// The bound is also the maximum number of stochastic branch selections on the device.
inline unsigned validate_material_graph(const std::vector<Material> &materials) {
    std::vector<unsigned> depth(materials.size()), state(materials.size());
    auto visit = [&](auto &&self, std::uint32_t id, unsigned nesting) -> unsigned {
        if (id >= materials.size()) throw std::invalid_argument("mix material reference is out of range");
        if (state[id] == 1) throw std::invalid_argument("cycle in mix materials");
        if (nesting > 32) throw std::invalid_argument("mix material depth exceeds 32");
        if (state[id] == 2) return depth[id];
        state[id] = 1;
        const auto &m = materials[id];
        if (m.kind == MaterialKind::Mix) {
            if (!std::isfinite(m.mix_amount) || m.mix_amount < 0 || m.mix_amount > 1)
                throw std::invalid_argument("mix amount must be in [0,1]");
            for (auto child : {m.first_material, m.second_material}) {
                const auto child_depth = self(self, child, nesting + 1);
                if (materials[child].kind == MaterialKind::Interface || materials[child].alpha_texture)
                    throw std::invalid_argument(
                        "mix children cannot have interface or cutout coverage; put alpha on the mix");
                depth[id] = std::max(depth[id], child_depth + 1);
            }
            if (depth[id] > 32) throw std::invalid_argument("mix material depth exceeds 32");
        }
        state[id] = 2;
        return depth[id];
    };
    unsigned maximum = 0;
    for (std::uint32_t id = 0; id < materials.size(); ++id) maximum = std::max(maximum, visit(visit, id, 0));
    return maximum;
}

} // namespace sowilo
