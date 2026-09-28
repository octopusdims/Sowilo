#pragma once
#include "volume/tracking_segment.hpp"

namespace sowilo::gpu::volume {
// A realized tracking is a function, not just a terminal weight. On each open
// piece T(t) = prefix * exp(-integral(control)); Poisson events introduce
// jumps between pieces. Streaming/replaying this representation avoids a fixed
// event-array capacity (and therefore avoids overflow truncation on long rays).
struct TransmittancePiece {
    Float begin, end;
    Float3 prefix, extinction;
    ControlPolynomial control;
    Float3 at(F t) const { return prefix * exponential(control.average(begin, t), t - begin); }
    Float3 source_integral(V3 emission, UInt &state) const {
        // Multiply the source before the length: an empty tail may extend to
        // FLT_MAX while a legitimate residual prefix is greater than one.
        auto analytic = [&] { return prefix * emission * attenuation_integral(extinction, end - begin); };
        if (!control.varying) return analytic();
        auto nonzero = [](V3 value) { return maximum(maximum_component(value), maximum_component(-value)) > 0.f; };
        const auto varying = nonzero(control.c[1]) | nonzero(control.c[2]) | nonzero(control.c[3]);
        Float3 integral = runes::float3{};
        // exp(-quartic) has no elementary integral. An independent uniform
        // source quadrature node preserves the emission integral in expectation.
        // A trilinear mode may also traverse constant pieces; integrate those exactly.
        if_else(
            varying,
            [&] {
                const auto u = (cast<float>(sampling::pcg_step(state) >> 9u) + .5f) * 0x1p-23f;
                integral = scale(at(begin + (end - begin) * u) * emission, end - begin);
            },
            [&] { integral = analytic(); });
        return integral;
    }
};

template <class Visitor>
Float3 transmittance_function(Walker &walker, F limit, UInt seed, UInt &invalid, TransmittanceKind estimator,
                              ResidualControl control_kind, Visitor &&visit, float rate_scale = 1.f) {
    Float3 tr = runes::float3{1, 1, 1};
    UInt state = seed;
    Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u); },
           [&] {
               const auto segment = walker.interval(t, limit, estimator == TransmittanceKind::ResidualRatio);
               check_interval(t, segment.end, invalid);
               if_(invalid != 0u, [&] { break_(); });
               const auto parameters = tracking_segment(segment, estimator, control_kind, invalid, rate_scale);
               const auto &control = parameters.control;
               auto analytic = control;
               analytic.c[0] += segment.homogeneous_extinction;
               const auto rate = parameters.candidate_rate;
               while_([&] { return (t < segment.end) & (invalid == 0u); },
                      [&] {
                          Float candidate = segment.end;
                          if_((rate > 0.f) & (maximum_component(tr) > 0.f),
                              [&] { candidate = next_candidate(t, rate, state); });
                          const auto end = minimum(candidate, segment.end);
                          const auto average = analytic.average(t, end);
                          visit(TransmittancePiece{Float{t}, Float{end}, tr, Float3{average}, analytic}, segment);
                          tr = tr * exponential(average, end - t);
                          t = end;
                          if_(candidate >= segment.end, [&] { break_(); });
                          const auto residual = checked_residual(walker, segment, control, t, invalid);
                          if_(invalid != 0u, [&] { break_(); });
                          tr = tr * transmittance_event_weight(residual, rate, state, estimator);
                          check_tracking_weight(tr, invalid);
                      });
           });
    check_tracking_weight(tr, invalid);
    return tr;
}

struct FunctionValues {
    Float3 first = runes::float3{1, 1, 1}, second = runes::float3{1, 1, 1};
    Float3 homogeneous_emission = runes::float3{};
};
inline FunctionValues evaluate_function(Walker &walker, F limit, UInt seed, UInt &invalid, TransmittanceKind estimator,
                                        F first, F second) {
    FunctionValues result;
    UInt source_state = sampling::pcg_hash(seed ^ 0x517cc1b7u);
    transmittance_function(
        walker, limit, seed, invalid, estimator, ResidualControl::Paper,
        [&](const TransmittancePiece &piece, const Interval &interval) {
            if_((first >= piece.begin) & (first <= piece.end), [&] { result.first = piece.at(first); });
            if_((second >= piece.begin) & (second <= piece.end), [&] { result.second = piece.at(second); });
            result.homogeneous_emission += piece.source_integral(interval.homogeneous_emission, source_state);
        });
    return result;
}
} // namespace sowilo::gpu::volume
