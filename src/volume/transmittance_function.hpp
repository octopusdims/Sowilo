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
    Float3 source_integral(V3 emission, Var<std::uint32_t> &state) const {
        // Multiply the source before the length: an empty tail may extend to
        // FLT_MAX while a legitimate residual prefix is greater than one.
        auto analytic = [&] { return prefix * emission * attenuation_integral(extinction, end - begin); };
        if (!control.varying) return analytic();
        auto nonzero = [](V3 value) { return maximum(maximum_component(value), maximum_component(-value)) > 0.f; };
        const auto varying = nonzero(control.c[1].load()) | nonzero(control.c[2].load()) | nonzero(control.c[3].load());
        Var<runes::float3> integral = runes::float3{};
        // exp(-quartic) has no elementary integral. An independent uniform
        // source quadrature node preserves the emission integral in expectation.
        // A trilinear mode may also traverse constant pieces; integrate those exactly.
        if_else(
            varying,
            [&] {
                const auto u = (cast<float>(sampling::pcg_step(state) >> 9u) + .5f) * 0x1p-23f;
                integral.store(scale(at(begin + (end - begin) * u) * emission, end - begin));
            },
            [&] { integral.store(analytic()); });
        return integral.load();
    }
};

template <class Visitor>
Float3 transmittance_function(Walker &walker, F limit, UInt seed, Var<std::uint32_t> &invalid,
                              TransmittanceKind estimator, ResidualControl control_kind, Visitor &&visit,
                              float rate_scale = 1.f) {
    Var<runes::float3> tr = runes::float3{1, 1, 1};
    Var<std::uint32_t> state = seed;
    Var<float> t = 0.f;
    while_([&] { return (t.load() < limit) & (invalid.load() == 0u); },
           [&] {
               const auto segment = walker.interval(t.load(), limit, estimator == TransmittanceKind::ResidualRatio);
               check_interval(t.load(), segment.end.load(), invalid);
               if_(invalid.load() != 0u, [&] { break_(); });
               const auto parameters = tracking_segment(segment, estimator, control_kind, invalid, rate_scale);
               const auto &control = parameters.control;
               auto analytic = control.clone();
               analytic.c[0].store(analytic.c[0].load() + (segment.homogeneous_extinction.load()));
               const auto rate = parameters.candidate_rate.load();
               while_([&] { return (t.load() < segment.end.load()) & (invalid.load() == 0u); },
                      [&] {
                          Var<float> candidate = segment.end.load();
                          if_((rate > 0.f) & (maximum_component(tr.load()) > 0.f),
                              [&] { candidate.store(next_candidate(t.load(), rate, state)); });
                          const auto end = minimum(candidate.load(), segment.end.load());
                          const auto average = analytic.average(t.load(), end);
                          visit(TransmittancePiece{Float{t.load()}, Float{end}, tr.load(), Float3{average},
                                                   analytic.clone()},
                                segment);
                          tr.store(tr.load() * exponential(average, end - t.load()));
                          t.store(end);
                          if_(candidate.load() >= segment.end.load(), [&] { break_(); });
                          const auto residual = checked_residual(walker, segment, control, t.load(), invalid);
                          if_(invalid.load() != 0u, [&] { break_(); });
                          tr.store(tr.load() * transmittance_event_weight(residual, rate, state, estimator));
                          check_tracking_weight(tr.load(), invalid);
                      });
           });
    check_tracking_weight(tr.load(), invalid);
    return tr.load();
}

struct FunctionValues {
    Var<runes::float3> first = runes::float3{1, 1, 1}, second = runes::float3{1, 1, 1};
    Var<runes::float3> homogeneous_emission = runes::float3{};
};
inline FunctionValues evaluate_function(Walker &walker, F limit, UInt seed, Var<std::uint32_t> &invalid,
                                        TransmittanceKind estimator, F first, F second) {
    FunctionValues result;
    Var<std::uint32_t> source_state = sampling::pcg_hash(seed ^ 0x517cc1b7u);
    transmittance_function(
        walker, limit, seed, invalid, estimator, ResidualControl::Paper,
        [&](const TransmittancePiece &piece, const Interval &interval) {
            if_((first >= piece.begin) & (first <= piece.end), [&] { result.first.store(piece.at(first)); });
            if_((second >= piece.begin) & (second <= piece.end), [&] { result.second.store(piece.at(second)); });
            result.homogeneous_emission.store(
                result.homogeneous_emission.load() +
                (piece.source_integral(interval.homogeneous_emission.load(), source_state)));
        });
    return result;
}
} // namespace sowilo::gpu::volume
