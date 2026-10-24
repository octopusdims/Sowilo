#pragma once
#include <runes/struct.hpp>
namespace sowilo::volume_table {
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

namespace sowilo {
struct MediumInstance {
    std::uint32_t flags{}, material{~0u}, density_asset{~0u}, cells{}, cell_count{}, temperature_asset{~0u};
    runes::float3 support_lower{}, support_upper{};
    float density_scale{1.f}, emission_sampling_rate{};
    runes::float3 control_lower{}, control_upper{}, sigma_a{}, sigma_s{}, emission{};
    float anisotropy{};
    runes::float4x4 to_temperature{};
    float temperature_scale{}, temperature_offset{}, emission_scale{};
};
} // namespace sowilo
RUNES_STRUCT(sowilo::MediumInstance, flags, material, density_asset, cells, cell_count, temperature_asset,
             support_lower, support_upper, density_scale, emission_sampling_rate, control_lower, control_upper, sigma_a,
             sigma_s, emission, anisotropy, to_temperature, temperature_scale, temperature_offset, emission_scale);
