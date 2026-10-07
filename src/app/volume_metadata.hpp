#pragma once
#include "core/render_settings.hpp"
#include <optional>
#include <stdexcept>
#include <string_view>

namespace sowilo {
struct VolumeSamplingMetadata {
    std::string_view direct_sampling_requested;
    std::optional<std::string_view> direct_sampling_effective;
    std::string_view direction_guide;
};

// Resource preparation owns the policy decision. An absent effective value
// describes configuration before preparation; it never substitutes a default.
inline VolumeSamplingMetadata
volume_sampling_metadata(VolumeDirectSamplingKind requested, VolumeDirectionGuideKind guide,
                         std::optional<VolumeDirectSamplingKind> effective = std::nullopt) {
    const bool known = std::any_of(volume_direct_sampling_choices.begin(), volume_direct_sampling_choices.end(),
                                   [&](const auto &choice) { return choice.value == requested; });
    if (!known) throw std::invalid_argument("invalid requested volume direct sampling kind");
    validate_volume_direction_guide(guide);
    if (effective) {
        if (*effective != VolumeDirectSamplingKind::Collision &&
            *effective != VolumeDirectSamplingKind::DistanceEquiangularMis)
            throw std::invalid_argument(
                "effective volume direct sampling must be collision or distance-equiangular-mis");
        if (requested != VolumeDirectSamplingKind::Auto && requested != *effective)
            throw std::invalid_argument("effective volume direct sampling differs from an explicit request");
    }
    return {volume_direct_sampling_name(requested),
            effective ? std::optional{volume_direct_sampling_name(*effective)} : std::nullopt,
            volume_direction_guide_name(guide)};
}
} // namespace sowilo
