#pragma once

#include "camera/camera.hpp"
#include "scene/gpu_scene.hpp"
#include <cstdint>
#include <vector>

namespace sowilo {

struct AovPixel {
    bool hit{};
    Vec3 position{}, geometric_normal{}, shading_normal{};
    Vec2 uv{};
    float t{};
    std::uint32_t instance_index{~0u}, primitive_index{~0u};
};
struct AovImage {
    std::uint32_t width{}, height{};
    std::vector<AovPixel> pixels;
};

// One primary ray through each pixel center; rows run top to bottom. Normals
// and UVs are raw values, without display mapping or camera-facing flips.
// A miss has zero attributes, t = FLT_MAX and invalid instance/primitive IDs.
[[nodiscard]] AovImage render_aovs(const runes::Device &, const GpuScene &, const Camera &, std::uint32_t width,
                                   std::uint32_t height);

} // namespace sowilo
