#pragma once
#include <algorithm>
#include <cstdint>
#include <array>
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
inline constexpr std::array<std::string_view, 4> aov_names{"shadow", "ng", "ns", "ns-raw"};
inline constexpr std::uint32_t aov_bit(Aov aov) { return 1u << static_cast<unsigned>(aov); }

template <typename T> struct Choice {
    std::string_view name;
    T value;
};
template <typename T, std::size_t N>
constexpr std::string_view choice_name(T value, const std::array<Choice<T>, N> &choices, std::string_view fallback) {
    for (const auto &choice : choices)
        if (choice.value == value) return choice.name;
    return fallback;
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

struct RenderSettings {
    std::uint64_t seed{};
    std::uint32_t depth{4};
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
