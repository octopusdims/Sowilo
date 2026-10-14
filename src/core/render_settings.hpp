#pragma once
#include "core/choice.hpp"
#include <algorithm>
#include <cstdint>
#include <array>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace sowilo {
enum class SamplerKind { Independent, Sobol };
enum class LightSamplerKind { Uniform, Power, Bvh };
enum class TransmittanceKind { Delta, Ratio, ResidualRatio };
enum class VolumeSamplingKind { Collision };
enum class VolumeDirectSamplingKind { Collision };
enum class VolumeDirectionGuideKind { Phase };
enum class VolumeControlKind { Constant };
enum class VolumeControlGrid { Bounds };
struct VolumeControlSettings {
    VolumeControlKind kind{VolumeControlKind::Constant};
    VolumeControlGrid grid{VolumeControlGrid::Bounds};
};

enum class Aov : unsigned { Shadow, Ng, Ns, NsRaw };
inline constexpr std::array aov_choices{Choice{"shadow", Aov::Shadow}, Choice{"ng", Aov::Ng}, Choice{"ns", Aov::Ns},
                                        Choice{"ns-raw", Aov::NsRaw}};
inline constexpr std::uint32_t aov_bit(Aov aov) { return 1u << static_cast<unsigned>(aov); }
[[nodiscard]] inline std::string_view aov_name(Aov aov) {
    const auto name = choice_name(aov, aov_choices, std::string_view{});
    if (name.empty()) throw std::invalid_argument("invalid AOV");
    return name;
}
[[nodiscard]] inline std::optional<Aov> aov_from_name(std::string_view name) {
    return choice_from_name(name, aov_choices);
}

inline constexpr std::array sampler_choices{Choice{"independent", SamplerKind::Independent},
                                            Choice{"sobol", SamplerKind::Sobol}};
inline constexpr std::array light_sampler_choices{Choice{"power", LightSamplerKind::Power},
                                                  Choice{"uniform", LightSamplerKind::Uniform},
                                                  Choice{"bvh", LightSamplerKind::Bvh}};
inline constexpr std::array transmittance_choices{Choice{"rrt", TransmittanceKind::ResidualRatio},
                                                  Choice{"rt", TransmittanceKind::Ratio},
                                                  Choice{"dt", TransmittanceKind::Delta}};
inline constexpr std::array volume_sampling_choices{Choice{"collision", VolumeSamplingKind::Collision}};
inline constexpr std::array volume_direct_sampling_choices{Choice{"collision", VolumeDirectSamplingKind::Collision}};
inline constexpr std::array volume_direction_guide_choices{Choice{"phase", VolumeDirectionGuideKind::Phase}};
inline constexpr std::array volume_control_choices{Choice{"constant", VolumeControlKind::Constant}};
inline constexpr std::array volume_control_grid_choices{Choice{"bounds", VolumeControlGrid::Bounds}};

inline constexpr std::string_view sampler_name(SamplerKind kind) {
    return choice_name(kind, sampler_choices, "independent");
}
inline constexpr std::string_view light_sampler_name(LightSamplerKind kind) {
    return choice_name(kind, light_sampler_choices, "power");
}
inline constexpr std::string_view transmittance_name(TransmittanceKind kind) {
    return choice_name(kind, transmittance_choices, "rrt");
}
inline constexpr std::string_view volume_sampling_name(VolumeSamplingKind kind) {
    return choice_name(kind, volume_sampling_choices, "collision");
}
inline constexpr std::string_view volume_direct_sampling_name(VolumeDirectSamplingKind kind) {
    return choice_name(kind, volume_direct_sampling_choices, "collision");
}
inline constexpr std::string_view volume_direction_guide_name(VolumeDirectionGuideKind kind) {
    return choice_name(kind, volume_direction_guide_choices, "phase");
}
inline constexpr std::string_view volume_control_name(VolumeControlKind kind) {
    return choice_name(kind, volume_control_choices, "constant");
}
inline constexpr std::string_view volume_control_grid_name(VolumeControlGrid kind) {
    return choice_name(kind, volume_control_grid_choices, "bounds");
}

// Scene files and --depth share these bounds. The CLI help text states the same numbers.
inline constexpr std::uint32_t default_path_depth = 4;
inline constexpr std::uint32_t max_path_depth = 1024;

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
