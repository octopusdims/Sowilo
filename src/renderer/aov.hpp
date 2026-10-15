#pragma once
#include "film/aov_image.hpp"
#include "camera/camera.hpp"
#include "scene/gpu_scene.hpp"
namespace sowilo {
[[nodiscard]] AovImage render_aovs(const runes::Device &, const GpuScene &, const Camera &, std::uint32_t width,
                                   std::uint32_t height);

} // namespace sowilo
