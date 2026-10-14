#pragma once
#include <cstdint>

namespace sowilo {
// Scene files and --depth share these bounds. The CLI help text states the same numbers.
inline constexpr std::uint32_t default_path_depth = 4;
inline constexpr std::uint32_t max_path_depth = 1024;
} // namespace sowilo
