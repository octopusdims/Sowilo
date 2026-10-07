#pragma once

#include "texture/image_rgb.hpp"
#include "core/error.hpp"

#include <filesystem>

namespace sowilo {

[[nodiscard]] ImageRgb load_pfm(const std::filesystem::path &path);

} // namespace sowilo
