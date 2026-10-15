#pragma once
#include <cstdint>

namespace sowilo::volume_table {
inline constexpr unsigned field_node_meta_stride = 2, field_node_value_stride = 6;
enum FieldFlag : std::uint32_t { Scalar = 1u, Constant = 2u };
// Field meta: node meta base, node count, value base, FieldFlag.
// Field values: lower/upper. Node meta 0: VolumeFieldOp, input indices[3];
// node meta 1: value base, asset ID, ramp value base/count. Node values:
// lower/upper/parameters, to_index[3]. Ramp row: position/value RGB.
} // namespace sowilo::volume_table
