#pragma once
#include "core/choice.hpp"
#include <string_view>

namespace sowilo {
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

inline constexpr std::array transmittance_choices{Choice{"rrt", TransmittanceKind::ResidualRatio},
                                                  Choice{"rt", TransmittanceKind::Ratio},
                                                  Choice{"dt", TransmittanceKind::Delta}};
inline constexpr std::array volume_sampling_choices{Choice{"collision", VolumeSamplingKind::Collision}};
inline constexpr std::array volume_direct_sampling_choices{Choice{"collision", VolumeDirectSamplingKind::Collision}};
inline constexpr std::array volume_direction_guide_choices{Choice{"phase", VolumeDirectionGuideKind::Phase}};
inline constexpr std::array volume_control_choices{Choice{"constant", VolumeControlKind::Constant}};
inline constexpr std::array volume_control_grid_choices{Choice{"bounds", VolumeControlGrid::Bounds}};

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
} // namespace sowilo
