#pragma once

#include "core/math.hpp"
#include "assets/image_rgb.hpp"

#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <cstdint>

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
        if (!finite(pixel) || pixel[0] < 0.f || pixel[1] < 0.f || pixel[2] < 0.f)
            throw std::invalid_argument("environment radiance must be finite and nonnegative");
}

inline void validate_environment(const Environment &source) {
    auto valid = [](bool condition, const char *message) {
        if (!condition) throw std::invalid_argument(std::string("environment: ") + message);
    };
    const std::uint64_t count = static_cast<std::uint64_t>(source.image.width) * source.image.height;
    valid(source.image.width && source.image.height && count == source.image.pixels.size(),
          "invalid image dimensions or pixel count");
    // Random draws and device arithmetic have 24-bit float precision.
    valid(count <= (1u << 24), "image exceeds the 24-bit alias sampling address range");
    valid(source.projection == EnvironmentProjection::LatLong || source.projection == EnvironmentProjection::EqualArea,
          "unsupported projection");
    valid(finite(source.scale) && source.scale[0] >= 0.f && source.scale[1] >= 0.f && source.scale[2] >= 0.f,
          "scale must be finite and nonnegative");
    for (const float value : source.rotation) valid(std::isfinite(value), "rotation must be finite");
    for (unsigned a = 0; a != 3; ++a)
        for (unsigned b = a; b != 3; ++b) {
            double product = 0.;
            for (unsigned k = 0; k != 3; ++k)
                product += static_cast<double>(source.rotation[a * 3 + k]) * source.rotation[b * 3 + k];
            valid(std::abs(product - (a == b ? 1. : 0.)) <= 1e-4,
                  "rotation must be orthonormal (either handedness)");
        }
    validate_environment_radiance(source.image);
    for (const auto pixel : source.image.pixels)
        valid(finite(pixel * source.scale), "scaled radiance must be finite and nonnegative");
}

} // namespace sowilo
