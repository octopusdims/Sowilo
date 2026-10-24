#pragma once
#include <runes/struct.hpp>
namespace sowilo {
struct EmissionNode {
    float cdf_lower{}, cdf_upper{}, unit_pdf{};
    std::uint32_t children{}; // Local octree index; zero denotes a leaf.
};
struct VolumeEmitter {
    std::uint32_t nodes{}, node_count{}, region{};
    runes::float4x4 unit_to_world{}, world_to_unit{};
    float cdf_lower{}, cdf_upper{}, volume_scale{};
};
} // namespace sowilo
RUNES_STRUCT(sowilo::EmissionNode, cdf_lower, cdf_upper, unit_pdf, children);
RUNES_STRUCT(sowilo::VolumeEmitter, nodes, node_count, region, unit_to_world, world_to_unit, cdf_lower, cdf_upper,
             volume_scale);
