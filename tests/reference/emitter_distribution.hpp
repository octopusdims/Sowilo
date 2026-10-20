#pragma once
#include "reference/volumes.hpp"
#include "light/emitter_distribution.hpp"
#include <span>

namespace sowilo {
// Adapt only CPU metadata to the shared planner; Reference descriptors stay test-only.
[[nodiscard]] VolumeEmissionProposal make_volume_emission_proposal(const ReferenceVolume &, const Medium &);
void upload_volume_emitters(const runes::Device &, std::span<const VolumeEmissionProposal>, ReferenceVolumes &);
} // namespace sowilo
