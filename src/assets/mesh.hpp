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
    // An authored face ID per triangle. Multiple triangles may share one source face.
    std::vector<std::uint32_t> source_face_ids;
    // Native cubic B-spline controls, with radius in W and one first-control index per span.
    std::vector<runes::float4> curve_controls;
    std::vector<std::uint32_t> curve_spans;
    std::vector<Vec3> curve_normals;
};

} // namespace sowilo
