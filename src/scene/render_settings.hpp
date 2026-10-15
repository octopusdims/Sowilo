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
};

inline void validate_volume_direct_sampling(const RenderSettings &settings) {
    if (settings.volume_sampling != VolumeSamplingKind::Collision ||
        settings.volume_direct_sampling != VolumeDirectSamplingKind::Collision ||
        settings.volume_direction_guide != VolumeDirectionGuideKind::Phase ||
        settings.volume_control.kind != VolumeControlKind::Constant ||
        settings.volume_control.grid != VolumeControlGrid::Bounds)
        throw std::invalid_argument("unsupported volume sampling settings");
}
} // namespace sowilo
