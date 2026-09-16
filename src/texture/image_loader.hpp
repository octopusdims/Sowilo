#pragma once

#include "light/environment.hpp"
#include "core/error.hpp"

#include <filesystem>

namespace sowilo {

// Linear RGB reflectance in [0,1], top-to-bottom. PNG is decoded from sRGB;
// PFM and EXR are linear. Unsupported extensions are errors.
[[nodiscard]] ImageRgb load_reflectance_image(const std::filesystem::path &path, bool decode_srgb = true);

} // namespace sowilo
