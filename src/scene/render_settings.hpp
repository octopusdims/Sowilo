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
    bool volume_statistics{};
    operator TransportSettings() const { return {transmittance, volume_statistics}; }
};

} // namespace sowilo
