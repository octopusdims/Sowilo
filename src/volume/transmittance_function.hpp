#pragma once
#include "volume/ratio_tracking.hpp"

namespace sowilo::gpu::volume {
// A realized tracking is a function, not just a terminal weight. On each open
// piece T(t) = prefix * exp(-integral(control)); Poisson events introduce
// jumps between pieces. Streaming/replaying this representation avoids a fixed
// event-array capacity (and therefore avoids overflow truncation on long rays).
struct TransmittancePiece {
    Float begin, end;
    Float3 prefix, extinction;
    ControlPolynomial control;
    Float3 at(F t) const { return prefix*exponential(control.average(begin,t),t-begin); }
    Float3 source_integral(V3 emission,UInt &state) const {
        // Multiply the source before the length: an empty tail may extend to
        // FLT_MAX while a legitimate residual prefix is greater than one.
        auto analytic=[&] { return prefix*emission*attenuation_integral(extinction,end-begin); };
        if (!control.varying) return analytic();
        auto nonzero=[](V3 value) {
            return maximum(maximum_component(value),maximum_component(-value))>0.f;
        };
        const auto varying=nonzero(control.c[1]) | nonzero(control.c[2]) | nonzero(control.c[3]);
        Float3 integral=runes::float3{};
        // exp(-quartic) has no elementary integral. An independent uniform
        // source quadrature node preserves the emission integral in expectation.
        // A trilinear mode may also traverse constant pieces; integrate those exactly.
        if_else(varying,[&] {
            const auto u=(cast<float>(sampling::pcg_step(state)>>9u)+.5f)*0x1p-23f;
            integral=scale(at(begin+(end-begin)*u)*emission,end-begin);
        },[&] { integral=analytic(); });
        return integral;
    }
};

template<class Visitor>
Float3 transmittance_function(Walker &walker, F limit, UInt seed, UInt &invalid,
    TransmittanceKind estimator, ResidualControl control_kind, Visitor &&visit, float rate_scale=1.f) {
    Float3 tr=runes::float3{1,1,1};
    UInt state=seed; Float t=0.f;
    while_([&] { return (t<limit)&(invalid==0u); },[&] {
        const auto segment=walker.interval(t,limit,estimator==TransmittanceKind::ResidualRatio);
        if_(!(segment.end>t),[&] { invalid=2u; break_(); });
        ControlPolynomial control;
        if (estimator==TransmittanceKind::ResidualRatio) control=control_polynomial(segment,control_kind);
        auto analytic=control;
        analytic.c[0]+=segment.homogeneous_extinction;
        Float rate=maximum_component(segment.heterogeneous_extinction_bound);
        if (estimator==TransmittanceKind::ResidualRatio) if_(rate>0.f,[&] {
            rate=residual_rate(segment,control);
            if (rate_scale!=1.f) rate=next_float_up(rate_scale*rate);
        });
        while_([&] { return (t<segment.end)&(invalid==0u); },[&] {
            Float candidate=segment.end;
            if_((rate>0.f)&(maximum_component(tr)>0.f),[&] { candidate=next_candidate(t,rate,state); });
            const auto end=minimum(candidate,segment.end);
            const auto average=analytic.average(t,end);
            visit(TransmittancePiece{Float{t},Float{end},tr,Float3{average},analytic},segment);
            tr=tr*exponential(average,end-t);
            t=end;
            if_(candidate>=segment.end,[&] { break_(); });
            const auto extinction=walker.heterogeneous_extinction(t);
            if_(!finite3(extinction) | (maximum_component(extinction-segment.heterogeneous_extinction_bound)>0.f) |
                (maximum_component(segment.heterogeneous_extinction_minimum-extinction)>0.f),[&] { invalid=2u; break_(); });
            const auto residual=extinction-control.at(t);
            if (control.varying) if_((maximum_component(residual-segment.residual_maximum)>0.f) |
                (maximum_component(segment.residual_minimum-residual)>0.f),[&] { invalid=2u; break_(); });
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
    UInt source_state=sampling::pcg_hash(seed^0x517cc1b7u);
    transmittance_function(walker,limit,seed,invalid,estimator,ResidualControl::Paper,
        [&](const TransmittancePiece &piece,const Interval &interval) {
            if_((first>=piece.begin)&(first<=piece.end),[&] { result.first=piece.at(first); });
            if_((second>=piece.begin)&(second<=piece.end),[&] { result.second=piece.at(second); });
            result.homogeneous_emission+=piece.source_integral(interval.homogeneous_emission,source_state);
        });
    return result;
}
} // namespace sowilo::gpu::volume
