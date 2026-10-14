#pragma once

#include "core/math.hpp"
#include "texture/image_rgb.hpp"

#include <array>
#include <filesystem>
#include <stdexcept>

namespace sowilo {

enum class EnvironmentProjection { LatLong, EqualArea };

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

inline void validate_environment_radiance(const ImageRgb &image) {
    for (const auto pixel : image.pixels)
        if (!finite(pixel) || pixel.x < 0.f || pixel.y < 0.f || pixel.z < 0.f)
            throw std::invalid_argument("environment radiance must be finite and nonnegative");
}

} // namespace sowilo
