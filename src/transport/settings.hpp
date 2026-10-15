#pragma once
#include "core/choice.hpp"
#include "medium/control_settings.hpp"
#include <string_view>
#include <stdexcept>

namespace sowilo {
enum class TransmittanceKind { Delta, Ratio, ResidualRatio };
enum class VolumeSamplingKind { Collision };
enum class VolumeDirectSamplingKind { Collision };
enum class VolumeDirectionGuideKind { Phase };

inline constexpr std::array transmittance_choices{Choice{"rrt", TransmittanceKind::ResidualRatio},
                                                  Choice{"rt", TransmittanceKind::Ratio},
                                                  Choice{"dt", TransmittanceKind::Delta}};
inline constexpr std::array volume_sampling_choices{Choice{"collision", VolumeSamplingKind::Collision}};
inline constexpr std::array volume_direct_sampling_choices{Choice{"collision", VolumeDirectSamplingKind::Collision}};
inline constexpr std::array volume_direction_guide_choices{Choice{"phase", VolumeDirectionGuideKind::Phase}};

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
struct TransportSettings {
    TransmittanceKind transmittance{TransmittanceKind::ResidualRatio};
    VolumeSamplingKind volume_sampling{VolumeSamplingKind::Collision};
    bool volume_statistics{};
    VolumeControlSettings volume_control;
    VolumeDirectSamplingKind volume_direct_sampling{VolumeDirectSamplingKind::Collision};
    VolumeDirectionGuideKind volume_direction_guide{VolumeDirectionGuideKind::Phase};
};

inline void validate_volume_direct_sampling(const TransportSettings &settings) {
    if (settings.volume_sampling != VolumeSamplingKind::Collision ||
        settings.volume_direct_sampling != VolumeDirectSamplingKind::Collision ||
        settings.volume_direction_guide != VolumeDirectionGuideKind::Phase ||
        settings.volume_control.kind != VolumeControlKind::Constant ||
        settings.volume_control.grid != VolumeControlGrid::Bounds)
        throw std::invalid_argument("unsupported volume sampling settings");
}
} // namespace sowilo
