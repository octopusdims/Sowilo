#pragma once
#include "core/choice.hpp"
#include "film/aov.hpp"
#include "integrator/settings.hpp"
#include "sampler/sequence/settings.hpp"
#include "sampler/light/settings.hpp"
#include "transport/settings.hpp"
#include <cstdint>
#include <stdexcept>

namespace sowilo {
enum class ColorMode { Rgb, Spectral };
inline constexpr std::array color_mode_choices{Choice{"rgb", ColorMode::Rgb}, Choice{"spectral", ColorMode::Spectral}};
inline constexpr std::string_view color_mode_name(ColorMode mode) { return choice_name(mode, color_mode_choices, {}); }

struct RenderSettings {
    std::uint64_t seed{};
    std::uint32_t depth{default_path_depth};
    SamplerKind sampler{SamplerKind::Independent};
    LightSamplerKind light_sampler{LightSamplerKind::Power};
    std::uint32_t aovs{};
    TransmittanceKind transmittance{TransmittanceKind::ResidualRatio};
    bool volume_statistics{};
    ColorMode color_mode{ColorMode::Rgb};
    bool volume_multiple_scattering{true};
    operator TransportSettings() const { return {transmittance, volume_statistics}; }
};

} // namespace sowilo
