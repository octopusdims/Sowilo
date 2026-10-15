#pragma once
#include "core/choice.hpp"
#include <string_view>

namespace sowilo {
enum class VolumeControlKind { Constant };
enum class VolumeControlGrid { Bounds };
struct VolumeControlSettings {
    VolumeControlKind kind{VolumeControlKind::Constant};
    VolumeControlGrid grid{VolumeControlGrid::Bounds};
};
inline constexpr std::array volume_control_choices{Choice{"constant", VolumeControlKind::Constant}};
inline constexpr std::array volume_control_grid_choices{Choice{"bounds", VolumeControlGrid::Bounds}};
inline constexpr std::string_view volume_control_grid_name(VolumeControlGrid kind) {
    return choice_name(kind, volume_control_grid_choices, "bounds");
}
} // namespace sowilo
