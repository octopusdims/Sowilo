#pragma once
#include "film/aov.hpp"
#include "integrator/settings.hpp"
#include "sampler/sequence/settings.hpp"
#include "sampler/light/settings.hpp"
#include "transport/settings.hpp"
#include <cstdint>
#include <stdexcept>

namespace sowilo {
struct RenderSettings {
    std::uint64_t seed{};
    std::uint32_t depth{default_path_depth};
    SamplerKind sampler{SamplerKind::Independent};
    LightSamplerKind light_sampler{LightSamplerKind::Power};
    std::uint32_t aovs{};
    TransmittanceKind transmittance{TransmittanceKind::ResidualRatio};
    VolumeSamplingKind volume_sampling{VolumeSamplingKind::Collision};
    bool volume_statistics{};
    VolumeControlSettings volume_control;
    VolumeDirectSamplingKind volume_direct_sampling{VolumeDirectSamplingKind::Collision};
    VolumeDirectionGuideKind volume_direction_guide{VolumeDirectionGuideKind::Phase};
    operator TransportSettings() const {
        return {transmittance,  volume_sampling,        volume_statistics,
                volume_control, volume_direct_sampling, volume_direction_guide};
    }
};

} // namespace sowilo
