#pragma once
#include "volume/density_grid.hpp"
#include "volume/gpu_volumes.hpp"

namespace sowilo {
// The density majorant is an importance proxy, not a replacement for emission.
// Actual sources and transmittance are always evaluated along the sampled ray.
struct VolumeEmissionProposal {
    Mat4 unit_to_world;
    std::vector<MajorantNode> topology;
    std::vector<double> mass;
};
[[nodiscard]] VolumeEmissionProposal make_volume_emission_proposal(const GpuVolume &, const Medium &);
void upload_volume_emitters(const runes::Device &, std::span<const VolumeEmissionProposal>, GpuVolumes &);
} // namespace sowilo
