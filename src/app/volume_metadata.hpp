#pragma once
#include <algorithm>
#include "scene/render_settings.hpp"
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
    if (guide != VolumeDirectionGuideKind::Phase) throw std::invalid_argument("unsupported volume direction guide");
    if (effective && *effective != VolumeDirectSamplingKind::Collision)
        throw std::invalid_argument("unsupported effective volume direct sampling");
    return {volume_direct_sampling_name(requested),
            effective ? std::optional{volume_direct_sampling_name(*effective)} : std::nullopt,
            volume_direction_guide_name(guide)};
}
} // namespace sowilo
