#pragma once

#include "light/environment.hpp"
#include "core/error.hpp"

namespace sowilo {

[[nodiscard]] ImageRgb load_pfm(const std::filesystem::path &path);

} // namespace sowilo
