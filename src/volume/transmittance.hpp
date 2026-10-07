#pragma once
#include "volume/ratio_tracking.hpp"
#include "volume/residual_ratio_tracking.hpp"
#include "volume/ray_marching.hpp"
#include "volume/power_series.hpp"
#include "volume/unbiased_ray_marching.hpp"

namespace sowilo::gpu::volume {
inline Float3 transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                            Var<std::uint32_t> &invalid, UInt medium = UInt{0u}, TransmittanceMethod method = {},
                            const TransmittanceOptions &options = {}) {
    const auto estimator = method.kind();
    // This host branch specializes the recorded kernel, with no per-ray mode switch.
    if (estimator == TransmittanceKind::RayMarchingMidpoint || estimator == TransmittanceKind::RayMarchingJittered)
        return ray_marching(volumes, origin, direction, limit, seed, invalid, medium, options.ray_marching_steps,
                            estimator == TransmittanceKind::RayMarchingJittered, options.statistics,
                            options.optical_depth)
            .transmittance.load();
    if (estimator == TransmittanceKind::PowerSeriesSingle)
        return single_term_series(volumes, origin, direction, limit, seed, invalid, medium, options.series_order,
                                  options.statistics, options.optical_depth);
    if (estimator == TransmittanceKind::PowerSeriesTruncated || estimator == TransmittanceKind::PowerSeriesRecursive ||
        estimator == TransmittanceKind::PowerSeriesCmf || estimator == TransmittanceKind::PowerSeriesCmfMajorant)
        return truncated_series(volumes, origin, direction, limit, seed, invalid, medium, estimator, options.statistics,
                                options.optical_depth);
    if (estimator == TransmittanceKind::UnbiasedRayMarching || estimator == TransmittanceKind::BiasedRayMarching)
        return unbiased_ray_marching(
            volumes, origin, direction, limit, seed, invalid, medium, estimator == TransmittanceKind::BiasedRayMarching,
            estimator == TransmittanceKind::UnbiasedRayMarching ? &method.workspace() : nullptr, options.statistics,
            options.optical_depth);
    if (estimator == TransmittanceKind::ResidualRatio)
        return residual_ratio_transmittance(volumes, origin, direction, limit, seed, invalid, medium, options);
    return detail::tracking_transmittance(volumes, origin, direction, limit, seed, invalid, medium, estimator, options);
}
} // namespace sowilo::gpu::volume
