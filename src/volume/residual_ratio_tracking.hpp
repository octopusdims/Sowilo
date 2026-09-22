#pragma once
#include "volume/tracking_common.hpp"
#include "volume/traversal.hpp"

namespace sowilo::gpu::volume {
inline Float3 residual_control(const Interval &segment, ResidualControl kind) {
    const auto lower = segment.heterogeneous_extinction_minimum;
    const auto bound = segment.heterogeneous_extinction_bound;
    const auto selected = kind == ResidualControl::Minimum ? lower :
        kind == ResidualControl::Average ? segment.heterogeneous_extinction_average :
        segment.heterogeneous_extinction_control;
    auto channel = [](F lo, F value, F hi) { return minimum(hi,maximum(lo,value)); };
    return make_float3(channel(extract<0>(lower),extract<0>(selected),extract<0>(bound)),
        channel(extract<1>(lower),extract<1>(selected),extract<1>(bound)),
        channel(extract<2>(lower),extract<2>(selected),extract<2>(bound)));
}
inline Float3 residual_ratio_transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                         UInt seed, UInt &invalid, UInt medium = UInt{0u},
                                         const TransmittanceOptions &options = {}) {
    Walker walker(volumes,origin,direction,limit,medium,false,options.statistics);
    Float3 tr = runes::float3{1,1,1};
    UInt state = seed; Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & (maximum_component(tr) > 0.f); }, [&] {
        const auto segment = walker.interval(t,limit);
        if_(!(segment.end > t), [&] { invalid = 2u; break_(); });
        const auto bound = segment.heterogeneous_extinction_bound;
        const auto lower = segment.heterogeneous_extinction_minimum;
        if_(maximum_component(bound) == 0.f, [&] {
            tr = tr * exponential(segment.homogeneous_extinction,segment.end-t);
            t = segment.end; continue_();
        });
        auto checked_extinction = [&](F position) {
            const auto extinction = walker.heterogeneous_extinction(position);
            if_(!finite3(extinction) | (maximum_component(extinction-bound) > 0.f) |
                (maximum_component(lower-extinction) > 0.f), [&] { invalid = 2u; });
            return extinction;
        };
        // Controls depend on cell geometry, not the current ray length. Min/mean
        // variants are available for isolated comparisons using the same tracker.
        const auto control = residual_control(segment,options.control);
        const auto analytic = segment.homogeneous_extinction + control;
        // Extinction is in [lower,bound], so this rate bounds the absolute residual
        // in every RGB channel. Homogeneous extinction never inflates the rate.
        const auto rate = next_float_up(maximum(maximum_component(control-lower),maximum_component(bound-control)));
        while_([&] { return (t < segment.end) & (invalid == 0u) & (maximum_component(tr) > 0.f); }, [&] {
            const auto candidate = next_candidate(t,rate,state);
            // Interleave analytic attenuation and residual weights; multiplying
            // exp(-control * full_length) first can underflow before compensation.
            tr = tr * exponential(analytic,minimum(candidate,segment.end)-t);
            if_(candidate >= segment.end, [&] { t = segment.end; break_(); });
            t = candidate;
            const auto residual = checked_extinction(t)-control;
            if_(invalid != 0u, [&] { break_(); });
            // Divide directly to avoid overflowing 1/rate for dilute media.
            tr = tr * make_float3(1.f-extract<0>(residual)/rate,
                1.f-extract<1>(residual)/rate,1.f-extract<2>(residual)/rate);
            // Negative residuals produce factors above one. Never clamp them.
            if_(!finite3(tr), [&] { invalid = 2u; });
            if (options.roulette) transmittance_roulette(tr,state);
        });
    });
    return tr;
}
} // namespace sowilo::gpu::volume
