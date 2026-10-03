#pragma once
#include "reference/gpu_volumes.hpp"
#include "volume/emitter_distribution.hpp"
#include <span>

namespace sowilo {
// Adapt only CPU metadata to the shared planner; GPU descriptors stay test-only.
[[nodiscard]] VolumeEmissionProposal make_volume_emission_proposal(const GpuVolume &, const Medium &);
void upload_volume_emitters(const runes::Device &, std::span<const VolumeEmissionProposal>, LegacyGpuVolumes &);
} // namespace sowilo
