#pragma once
#include "volume/ratio_tracking.hpp"

namespace sowilo::gpu::volume {
// A realized tracking is a function, not just a terminal weight. On each open
// piece T(t) = prefix * exp(-extinction * (t-begin)); Poisson events introduce
// jumps between pieces. Streaming/replaying this representation avoids a fixed
// event-array capacity (and therefore avoids overflow truncation on long rays).
struct TransmittancePiece {
    Float begin, end;
    Float3 prefix, extinction;
    Float3 at(F t) const { return prefix*exponential(extinction,t-begin); }
};

template<class Visitor>
Float3 transmittance_function(Walker &walker, F limit, UInt seed, UInt &invalid,
    TransmittanceKind estimator, ResidualControl control_kind, Visitor &&visit, float rate_scale=1.f) {
    Float3 tr=runes::float3{1,1,1};
    UInt state=seed; Float t=0.f;
    while_([&] { return (t<limit)&(invalid==0u); },[&] {
        const auto segment=walker.interval(t,limit);
        if_(!(segment.end>t),[&] { invalid=2u; break_(); });
        Float3 control=runes::float3{};
        if (estimator==TransmittanceKind::ResidualRatio) control=residual_control(segment,control_kind);
        const auto analytic=segment.homogeneous_extinction+control;
        Float rate=maximum_component(segment.heterogeneous_extinction_bound);
        if (estimator==TransmittanceKind::ResidualRatio) if_(rate>0.f,[&] {
            rate=next_float_up(rate_scale*maximum(maximum_component(control-segment.heterogeneous_extinction_minimum),
                maximum_component(segment.heterogeneous_extinction_bound-control)));
        });
        while_([&] { return (t<segment.end)&(invalid==0u); },[&] {
            Float candidate=segment.end;
            if_((rate>0.f)&(maximum_component(tr)>0.f),[&] { candidate=next_candidate(t,rate,state); });
            const auto end=minimum(candidate,segment.end);
            visit(TransmittancePiece{Float{t},Float{end},tr,Float3{analytic}},segment);
            tr=tr*exponential(analytic,end-t);
            t=end;
            if_(candidate>=segment.end,[&] { break_(); });
            const auto extinction=walker.heterogeneous_extinction(t);
            if_(!finite3(extinction) | (maximum_component(extinction-segment.heterogeneous_extinction_bound)>0.f) |
                (maximum_component(segment.heterogeneous_extinction_minimum-extinction)>0.f),[&] { invalid=2u; break_(); });
            const auto residual=extinction-control;
            Float3 weight=make_float3(1.f-extract<0>(residual)/rate,1.f-extract<1>(residual)/rate,1.f-extract<2>(residual)/rate);
            if (estimator==TransmittanceKind::Delta) {
                const auto u=random(state);
                weight=make_float3(cast<float>(u<extract<0>(weight)),cast<float>(u<extract<1>(weight)),cast<float>(u<extract<2>(weight)));
            }
            tr=tr*weight;
            if_(!finite3(tr),[&] { invalid=2u; });
        });
    });
    return tr;
}

struct FunctionValues {
    Float3 first=runes::float3{1,1,1}, second=runes::float3{1,1,1};
    Float3 homogeneous_emission=runes::float3{};
};
inline FunctionValues evaluate_function(Walker &walker,F limit,UInt seed,UInt &invalid,
    TransmittanceKind estimator,F first,F second) {
    FunctionValues result;
    transmittance_function(walker,limit,seed,invalid,estimator,ResidualControl::Paper,
        [&](const TransmittancePiece &piece,const Interval &interval) {
            if_((first>=piece.begin)&(first<=piece.end),[&] { result.first=piece.at(first); });
            if_((second>=piece.begin)&(second<=piece.end),[&] { result.second=piece.at(second); });
            result.homogeneous_emission+=piece.prefix*interval.homogeneous_emission*
                attenuation_integral(piece.extinction,piece.end-piece.begin);
        });
    return result;
}
} // namespace sowilo::gpu::volume
