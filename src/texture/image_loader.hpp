#pragma once

#include "texture/image_rgb.hpp"
#include "texture/image.hpp"
#include "core/error.hpp"
#include "core/startup_metrics.hpp"

#include <filesystem>

namespace sowilo {

// Linear nonnegative HDR radiance from PFM or EXR, without a reflectance bound.
[[nodiscard]] ImageRgb load_radiance_image(const std::filesystem::path &path);
// Reflectance in [0,1], top-to-bottom. PNG channels stay packed and are decoded
// when sampled; PFM and EXR remain linear. Unsupported extensions are errors.
[[nodiscard]] ImageTexture load_texture_image(const std::filesystem::path &path, bool decode_srgb = true,
                                              StartupMetrics *metrics = nullptr);

} // namespace sowilo
