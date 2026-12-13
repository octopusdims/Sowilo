#pragma once
#include "core/shader.hpp"
#include "transport/ratio_tracking.hpp"
#include "transport/residual_ratio_tracking.hpp"

namespace sowilo::dsl::volume {
inline Float3 transmittance(const VolumeResources &volumes, Float3 origin, Float3 direction, Float limit, UInt seed,
                            Var<std::uint32_t> &invalid, UInt medium = UInt{0u}, TransmittanceMethod method = {},
                            const TransmittanceOptions &options = {}, const SpectralContext *spectral = nullptr) {
    if (spectral && !volumes.spectral_spatial()) {
        // Constant homogeneous extinction needs no tracking candidates for any method.
        Walker walker(volumes, origin, direction, limit, medium, false, options.statistics, QueryRole::Extinction,
                      spectral);
        Var t = 0.f, tr = 1.f;
        $while (all(t < limit, invalid == 0u, tr > 0.f)) {
            const auto segment = walker.interval(t, limit);
            const auto end = def(segment.end);
            check_interval(t, end, invalid);
            const auto extinction = segment.homogeneous_extinction.x;
            check_tracking_rate(extinction, invalid);
            $if (invalid != 0u) {
                $break;
            };
            tr *= exp(-extinction * (end - t));
            t = end;
        };
        const auto value = Float3{tr};
        check_tracking_weight(value, invalid);
        return value;
    }
    const auto estimator = method.kind();
    if (estimator == TransmittanceKind::ResidualRatio)
        return residual_ratio_transmittance(volumes, origin, direction, limit, seed, invalid, medium, options, 1.f,
                                            spectral);
    return detail::tracking_transmittance(volumes, origin, direction, limit, seed, invalid, medium, estimator, options,
                                          spectral);
}
} // namespace sowilo::dsl::volume
