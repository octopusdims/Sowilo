#pragma once
#include <cstdint>
namespace sowilo::nano_layout {
inline constexpr std::uint32_t grid_size = 672, tree_size = 64;
inline constexpr std::uint32_t root_size = 64, root_count = 24, root_background = 28;
inline constexpr std::uint32_t root_tile_size = 32, root_child = 8, root_value = 20;
inline constexpr std::uint32_t upper_mask = 4128, upper_table = 8256, upper_size = 270400;
inline constexpr std::uint32_t lower_mask = 544, lower_table = 1088, lower_size = 33856;
inline constexpr std::uint32_t leaf_values = 96, leaf_size = 2144;
// Largest 32-byte-aligned buffer that still fits in a 32-bit byte offset.
inline constexpr std::uint64_t max_grid_bytes = 0xffffffe0ull;
} // namespace sowilo::nano_layout
