#pragma once

#include "core/math.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace sowilo {

enum class EnvironmentProjection { LatLong, EqualArea };

struct ImageRgb {
    std::uint32_t width{}, height{};
    // Top-to-bottom scanlines, RGB linear radiance. PFM's bottom-to-top rows are flipped on load.
    std::vector<Vec3> pixels;
};
struct Environment {
    std::filesystem::path source_path;
    ImageRgb image;
    Vec3 scale{1.f, 1.f, 1.f};
    // Row-major orthonormal basis, local environment direction -> world direction.
    // A handedness change is valid (the inherited Shaderball basis has determinant -1).
    // LatLong uses a +Y pole; EqualArea maps +Z to the center and -Z to corners.
    std::array<float, 9> rotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
    EnvironmentProjection projection{EnvironmentProjection::LatLong};
};

} // namespace sowilo
