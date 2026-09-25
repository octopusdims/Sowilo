#pragma once
#include "volume/residual_ratio_tracking.hpp"
#include "volume/ray_marching.hpp"
#include "volume/power_series.hpp"
#include "volume/unbiased_ray_marching.hpp"
#include "core/render_settings.hpp"

namespace sowilo::gpu::volume {
inline Float3 transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed, UInt &invalid,
                           UInt medium = UInt{0u}, TransmittanceKind estimator = TransmittanceKind::ResidualRatio,
                           const TransmittanceOptions &options = {}) {
    // This host branch specializes the recorded kernel, with no per-ray mode switch.
    if (estimator==TransmittanceKind::RayMarchingMidpoint || estimator==TransmittanceKind::RayMarchingJittered)
        return ray_marching(volumes,origin,direction,limit,seed,invalid,medium,options.ray_marching_steps,
            estimator==TransmittanceKind::RayMarchingJittered,options.statistics,options.optical_depth).transmittance;
    if (estimator==TransmittanceKind::PowerSeriesSingle)
        return single_term_series(volumes,origin,direction,limit,seed,invalid,medium,options.series_order,options.statistics,
            options.optical_depth);
    if (estimator==TransmittanceKind::PowerSeriesTruncated ||
        estimator==TransmittanceKind::PowerSeriesRecursive || estimator==TransmittanceKind::PowerSeriesCmf ||
        estimator==TransmittanceKind::PowerSeriesCmfMajorant)
        return truncated_series(volumes,origin,direction,limit,seed,invalid,medium,estimator,options.statistics,
            options.optical_depth);
    if (estimator==TransmittanceKind::UnbiasedRayMarching || estimator==TransmittanceKind::BiasedRayMarching)
        return unbiased_ray_marching(volumes,origin,direction,limit,seed,invalid,medium,
            estimator==TransmittanceKind::BiasedRayMarching,options.urm_workspace,options.statistics,
            options.optical_depth);
    if (estimator == TransmittanceKind::ResidualRatio)
        return residual_ratio_transmittance(volumes,origin,direction,limit,seed,invalid,medium,options);
    Walker walker(volumes,origin,direction,limit,medium,false,options.statistics,false);
    Float3 tr = runes::float3{1,1,1};
    UInt state = seed; Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & (maximum_component(tr) > 0.f); }, [&] {
        const auto segment = walker.interval(t,limit);
        check_interval(t,segment.end,invalid);
        if_(invalid != 0u, [&] { break_(); });
        const auto parameters = tracking_segment(segment,estimator,options.control,invalid);
        tr = tr * exponential(segment.homogeneous_extinction+parameters.control.c[0],segment.end-t);
        const auto rate = parameters.candidate_rate;
        if_(invalid != 0u, [&] { break_(); });
        if_(rate == 0.f, [&] { t = segment.end; continue_(); });
        while_([&] { return (t < segment.end) & (invalid == 0u) & (maximum_component(tr) > 0.f); }, [&] {
            const auto candidate = next_candidate(t,rate,state);
            if_(candidate >= segment.end, [&] { t = segment.end; break_(); });
            t = candidate;
            const auto residual = checked_residual(walker,segment,parameters.control,t,invalid);
            if_(invalid != 0u, [&] { break_(); });
            tr = tr * transmittance_event_weight(residual,rate,state,estimator);
            check_tracking_weight(tr,invalid);
            if (estimator == TransmittanceKind::Ratio && options.roulette) transmittance_roulette(tr,state);
        });
    });
    check_tracking_weight(tr,invalid);
    return tr;
}
} // namespace sowilo::gpu::volume
