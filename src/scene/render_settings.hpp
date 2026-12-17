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
enum class IntegratorKind { Path, Sppm };
inline constexpr std::array integrator_choices{Choice{"path", IntegratorKind::Path},
                                               Choice{"sppm", IntegratorKind::Sppm}};
inline constexpr std::string_view integrator_name(IntegratorKind kind) {
    return choice_name(kind, integrator_choices, {});
}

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
    IntegratorKind integrator{IntegratorKind::Path};
    // Zero selects a scene/raster dependent default when the option is absent.
    std::uint32_t photons_per_iteration{};
    float initial_radius{};
    float sppm_alpha{2.f / 3.f};
    bool mnee{}, mnee_statistics{};
    std::uint32_t mnee_trial_batch{4};
    operator TransportSettings() const { return {transmittance, volume_statistics}; }
};

} // namespace sowilo
