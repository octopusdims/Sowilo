#pragma once
#include "geometry/mesh.hpp"
#include "core/error.hpp"
#include <filesystem>

namespace sowilo {
struct PlyOptions {
    bool preserve_normal_magnitude{};
    bool discard_degenerate{};
};
[[nodiscard]] Mesh load_ply(const std::filesystem::path &, PlyOptions = {});
} // namespace sowilo
