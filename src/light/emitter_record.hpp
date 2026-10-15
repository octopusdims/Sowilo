#pragma once

namespace sowilo::volume_table {
inline constexpr unsigned emitter_value_stride = 7;
// Emitter meta: node value base/count, emitter value base, region ID.
// Emitter values: unit_to_world[3], world_to_unit[3], CDFlo/hi/volume scale.
// Emitter node: CDFlo/hi/unit PDF/bitcast(local child index).
} // namespace sowilo::volume_table
