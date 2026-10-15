#pragma once

#include "geometry/mesh.hpp"
#include "core/error.hpp"

#include <filesystem>

namespace sowilo {

[[nodiscard]] Mesh load_obj(const std::filesystem::path &path, bool preserve_normal_magnitude = false);

} // namespace sowilo
