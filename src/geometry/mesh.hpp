#pragma once

#include "core/math.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace sowilo {

struct Vertex {
    Vec3 position{};
    Vec3 normal{};
    Vec2 uv{};
    bool has_normal{};
    bool has_uv{};
};
struct Mesh {
    std::string name;
    std::vector<Vertex> vertices;
    std::vector<std::array<std::uint32_t, 3>> triangles;
    // Some source formats encode interpolation weights in normal magnitudes.
    // Keep those inverse-transformed values until the hit interpolation.
    bool preserve_normal_magnitude{};
    // Use canonical triangle coordinates when a face has no authored UVs.
    bool triangle_uvs{};
};

[[nodiscard]] Mesh make_quad_mesh(Vec3 a, Vec3 b, Vec3 c, Vec3 d);
[[nodiscard]] Mesh make_box_mesh(Vec3 minimum, Vec3 maximum);

} // namespace sowilo
