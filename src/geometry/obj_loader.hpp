#pragma once

#include "geometry/mesh.hpp"
#include "core/error.hpp"

#include <filesystem>

namespace sowilo {

[[nodiscard]] Mesh load_obj(const std::filesystem::path &path);

} // namespace sowilo
