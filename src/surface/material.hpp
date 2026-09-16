#pragma once

#include "core/math.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace sowilo {

enum class MaterialKind { Matte, Plastic, Conductor, Dielectric };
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
};

} // namespace sowilo
