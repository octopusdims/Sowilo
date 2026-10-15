#pragma once

namespace sowilo::volume_table {
enum class MaterialFieldRole : unsigned { Extinction, Albedo, G1, G2, Weight };
inline constexpr unsigned material_meta_stride = 2, material_value_stride = 3;
// Material meta 0: extinction, albedo, g1, g2 field IDs.
//               1: weight field ID, PhaseKind, reserved, material value base.
// Material values: extinction lower/upper/midpoint.
} // namespace sowilo::volume_table
