#pragma once

namespace sowilo::volume_table {
inline constexpr unsigned cell_value_stride = 4;
inline constexpr unsigned cell_extinction_upper = 0;
inline constexpr unsigned cell_extinction_lower = 1;
inline constexpr unsigned cell_extinction_mean = 2;
inline constexpr unsigned cell_residual_control = 3;
// Cell meta: children local index (zero=leaf), value base, reserved x2.
// Cell values: extinction upper/lower/mean (w=density max/min/mean),
// constant residual control.
} // namespace sowilo::volume_table
