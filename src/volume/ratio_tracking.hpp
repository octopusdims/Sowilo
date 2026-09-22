#pragma once
#include "volume/residual_ratio_tracking.hpp"
#include "core/render_settings.hpp"

namespace sowilo::gpu::volume {
inline Float3 transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed, UInt &invalid,
                           UInt medium = UInt{0u}, TransmittanceKind estimator = TransmittanceKind::ResidualRatio,
                           const TransmittanceOptions &options = {}) {
    // This host branch specializes the recorded kernel, with no per-ray mode switch.
    if (estimator == TransmittanceKind::ResidualRatio)
        return residual_ratio_transmittance(volumes,origin,direction,limit,seed,invalid,medium,options);
    Walker walker(volumes,origin,direction,limit,medium,false,options.statistics,false);
    Float3 tr = runes::float3{1,1,1};
    UInt state = seed; Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & (maximum_component(tr) > 0.f); }, [&] {
        const auto segment = walker.interval(t,limit);
        if_(!(segment.end > t), [&] { invalid = 2u; break_(); });
        tr = tr * exponential(segment.homogeneous_extinction,segment.end-t);
        const auto rate = maximum_component(segment.heterogeneous_extinction_bound);
        if_(rate == 0.f, [&] { t = segment.end; continue_(); });
        while_([&] { return (t < segment.end) & (invalid == 0u) & (maximum_component(tr) > 0.f); }, [&] {
            const auto candidate = next_candidate(t,rate,state);
            if_(candidate >= segment.end, [&] { t = segment.end; break_(); });
            t = candidate;
            const auto extinction = walker.heterogeneous_extinction(t);
            if_(!finite3(extinction) | (maximum_component(extinction-segment.heterogeneous_extinction_bound) > 0.f),
                [&] { invalid = 2u; break_(); });
            auto factor = [&](F s) { return 1.f-s/rate; };
            Float3 weight = make_float3(factor(extract<0>(extinction)),factor(extract<1>(extinction)),factor(extract<2>(extinction)));
            if (estimator == TransmittanceKind::Delta) {
                // Shared candidates/uniforms couple three valid binary RGB
                // estimators; each channel has collision probability sigma/rate.
                const auto u = random(state);
                weight = make_float3(cast<float>(u < extract<0>(weight)),
                    cast<float>(u < extract<1>(weight)),cast<float>(u < extract<2>(weight)));
            }
            tr = tr * weight;
            if (estimator == TransmittanceKind::Ratio && options.roulette) transmittance_roulette(tr,state);
        });
    });
    return tr;
}
} // namespace sowilo::gpu::volume
