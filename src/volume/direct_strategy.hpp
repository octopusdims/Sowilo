#pragma once
#include "core/render_settings.hpp"
#include "light/light_set.hpp"
#include "volume/region.hpp"
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>

namespace sowilo {
struct VolumeDirectStrategyDecision {
    VolumeDirectSamplingKind effective{VolumeDirectSamplingKind::Collision};
    std::string_view reason;
    // No bound is evaluated by the compatibility fallback. Publish null, not a
    // fabricated zero optical depth, in the existing renderer metadata field.
    double optical_depth_bound{std::numeric_limits<double>::quiet_NaN()};
};

// Keep the accepted "auto" spelling compatible while no cost/variance policy
// has passed independent validation. Light count and an extinction bound alone
// did not predict benefit. Explicit MIS remains available; a future policy must
// earn automatic use with independent equal-time measurements.
inline VolumeDirectStrategyDecision choose_volume_direct_sampling(VolumeDirectSamplingKind requested, const HostScene &,
                                                                  const HostLightSet &, std::span<const Volume>) {
    switch (requested) {
    case VolumeDirectSamplingKind::Collision:
        return {requested, "explicit-collision"};
    case VolumeDirectSamplingKind::DistanceEquiangularMis:
        return {requested, "explicit-distance-equiangular-mis"};
    case VolumeDirectSamplingKind::Auto:
        return {VolumeDirectSamplingKind::Collision, "auto-no-validated-policy"};
    }
    throw std::invalid_argument("invalid requested volume direct sampling kind");
}
} // namespace sowilo
