#pragma once

#include "assets/image_file.hpp"
#include "assets/image_rgb.hpp"
#include "core/error.hpp"
#include "core/startup_metrics.hpp"

#include <filesystem>

namespace sowilo {

// File pixels and format metadata. PNG stays packed. Reflectance constraints
// belong to the surface consumer; decoding preserves HDR values.
[[nodiscard]] ImageFile load_image_file(const std::filesystem::path &path, StartupMetrics *metrics = nullptr);
// Linear HDR pixels from PFM or EXR. Nonnegative radiance is an environment constraint.
[[nodiscard]] ImageRgb load_radiance_image(const std::filesystem::path &path);

} // namespace sowilo
