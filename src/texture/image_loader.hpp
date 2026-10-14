#pragma once

#include "assets/image_file.hpp"
#include "texture/image.hpp"
#include "core/error.hpp"
#include "core/startup_metrics.hpp"

#include <filesystem>

namespace sowilo {

// File pixels and format metadata. PNG stays packed. Reflectance limits are
// applied by adopt_reflectance_image, not here.
[[nodiscard]] ImageFile load_image_file(const std::filesystem::path &path, StartupMetrics *metrics = nullptr);
// Reflectance in [0,1]. sRGB applies only to packed PNG bytes.
[[nodiscard]] ImageTexture adopt_reflectance_image(ImageFile file, bool srgb, StartupMetrics *metrics = nullptr);
// Linear HDR pixels from PFM or EXR. Nonnegative radiance is an environment constraint.
[[nodiscard]] ImageRgb load_radiance_image(const std::filesystem::path &path);

} // namespace sowilo
