#pragma once
#include <cstdint>

namespace sowilo::volume_table {
inline constexpr unsigned logical_region_limit = 64;
inline constexpr unsigned logical_lobe_limit = logical_region_limit * 2u;
inline constexpr unsigned region_meta_stride = 3, region_value_stride = 19;
// Region value rows. A named matrix index is the first of three rows.
inline constexpr unsigned region_support_min = 3; // xyz bounds, w = density scale
inline constexpr unsigned region_support_max = 4; // xyz bounds, w = emission proposal rate
inline constexpr unsigned region_local_to_world = 5;
inline constexpr unsigned region_control_min = 8;
inline constexpr unsigned region_control_max = 9;
inline constexpr unsigned region_sigma_a = 10;
inline constexpr unsigned region_sigma_s = 11;
inline constexpr unsigned region_emission = 12; // xyz emission, w = legacy anisotropy
inline constexpr unsigned region_local_to_temperature = 13;
inline constexpr unsigned region_temperature = 16; // scale, offset, emission scale
// Region meta 0: flags, medium identity, material ID, density asset ID.
//             1: cell meta base/count, region value base, temperature asset ID.
//             2: emitter ID, reserved x3.
// Region values also store conservative world min/max at rows 17 and 18.
enum RegionFlag : std::uint32_t {
    Grid = 1u,
    Material = 2u,
    Unbounded = 4u,
    Emissive = 8u,
    Thermal = 16u,
    ExtinctionVarying = 32u,
    ScatteringVarying = 64u,
    EmissionVarying = 128u,
    TemperatureVarying = 256u,
    ScatteringSupport = 1024u,
};
} // namespace sowilo::volume_table
