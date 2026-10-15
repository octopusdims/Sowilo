#pragma once

namespace sowilo::volume_table {
inline constexpr unsigned asset_support_min = 1;
inline constexpr unsigned asset_support_max = 2;
// Asset meta: arena byte base, relative root byte, word count, value base.
// Asset values: background/range min/range max, support min/max (density only).
} // namespace sowilo::volume_table
