#pragma once
#include "medium/density_grid.hpp"
#include "scene/placed_volume.hpp"
#include "scene/region_plan.hpp"
#include <vector>

namespace sowilo {
// The density majorant is an importance proxy, not a replacement for emission.
// Actual sources and transmittance are always evaluated along the sampled ray.
struct VolumeEmissionProposal {
    Mat4 unit_to_world;
    std::vector<MajorantNode> topology;
    std::vector<double> mass;
};
[[nodiscard]] VolumeEmissionProposal make_volume_emission_proposal(const VolumeRegionPlan &, const Medium &);
} // namespace sowilo
