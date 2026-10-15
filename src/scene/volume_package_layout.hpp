#pragma once
#include <cstdint>

namespace sowilo::volume_table {
// Shared empty record id. Domain records use this sentinel; its value stays ~0.
inline constexpr std::uint32_t invalid = ~0u;
// Meta header 0: regions base/count, materials base/count.
//             1: assets base/count, fields base/count.
//             2: emitters base/count, blackbody value base, reserved.
inline constexpr unsigned header_rows = 3;
} // namespace sowilo::volume_table
