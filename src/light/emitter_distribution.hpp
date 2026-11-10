#pragma once
#include "medium/density_grid.hpp"
#include "medium/medium.hpp"
#include "medium/local_plan.hpp"
#include <vector>

namespace sowilo {
// The density majorant is an importance proxy, not a replacement for emission.
// Actual sources and transmittance are always evaluated along the sampled ray.
struct VolumeEmissionProposal {
    Mat4 unit_to_world = runes::identity_matrix<4>();
    std::vector<MajorantNode> topology;
    std::vector<double> mass;
};
[[nodiscard]] VolumeEmissionProposal make_volume_emission_proposal(const MediumLocalPlan &, const Medium &,
                                                                  const Mat4 &world_to_local, bool spectral = false);
} // namespace sowilo
