#pragma once
#include "medium/local_record.hpp"
namespace sowilo::volume_table {
inline constexpr std::uint32_t invalid = ~0u;
inline constexpr unsigned logical_region_limit = 64;
inline constexpr unsigned logical_lobe_limit = logical_region_limit * 2u;
} // namespace sowilo::volume_table
namespace sowilo {
struct VolumeRegion {
    std::uint32_t medium_id{}, emitter{~0u};
    MediumInstance medium;
    runes::float4x4 world_to_local{}, local_to_world{};
};
} // namespace sowilo
RUNES_STRUCT(sowilo::VolumeRegion, medium_id, emitter, medium, world_to_local, local_to_world);
