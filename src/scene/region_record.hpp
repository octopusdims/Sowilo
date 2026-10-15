#pragma once
#include "medium/local_record.hpp"
#include <cstdint>

namespace sowilo::volume_table {
inline constexpr unsigned logical_region_limit = 64;
inline constexpr unsigned logical_lobe_limit = logical_region_limit * 2u;
inline constexpr unsigned region_local_to_world = 5;
inline constexpr unsigned region_meta_stride = 3, region_value_stride = 19;
} // namespace sowilo::volume_table
