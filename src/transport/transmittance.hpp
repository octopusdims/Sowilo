#pragma once
#include "transport/ratio_tracking.hpp"
#include "transport/residual_ratio_tracking.hpp"

namespace sowilo::dsl::volume {
inline Float3 transmittance(const VolumeResources &volumes, V3 origin, V3 direction, F limit, UInt seed,
                            Var<std::uint32_t> &invalid, UInt medium = UInt{0u}, TransmittanceMethod method = {},
                            const TransmittanceOptions &options = {}) {
    const auto estimator = method.kind();
    if (estimator == TransmittanceKind::ResidualRatio)
        return residual_ratio_transmittance(volumes, origin, direction, limit, seed, invalid, medium, options);
    return detail::tracking_transmittance(volumes, origin, direction, limit, seed, invalid, medium, estimator, options);
}
} // namespace sowilo::dsl::volume
