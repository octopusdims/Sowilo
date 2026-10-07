#pragma once
#include "volume/tracking_common.hpp"
#include "volume/traversal.hpp"
#include <cmath>
#include <stdexcept>

namespace sowilo::gpu::volume {
inline Float3 residual_control(const Interval &segment, ResidualControl kind) {
    const auto lower = segment.heterogeneous_extinction_minimum.load();
    const auto bound = segment.heterogeneous_extinction_bound.load();
    const auto selected = kind == ResidualControl::Minimum   ? lower
                          : kind == ResidualControl::Average ? segment.heterogeneous_extinction_average.load()
                                                             : segment.heterogeneous_extinction_control.load();
    auto channel = [](F lo, F value, F hi) { return minimum(hi, maximum(lo, value)); };
    return make_float3(channel(extract<0>(lower), extract<0>(selected), extract<0>(bound)),
                       channel(extract<1>(lower), extract<1>(selected), extract<1>(bound)),
                       channel(extract<2>(lower), extract<2>(selected), extract<2>(bound)));
}
inline ControlPolynomial control_polynomial(const Interval &segment, ResidualControl kind) {
    if (segment.polynomial.varying && kind == ResidualControl::Paper) return segment.polynomial.clone();
    ControlPolynomial result;
    result.c[0].store(residual_control(segment, kind));
    return result;
}
inline Float residual_rate(const Interval &segment, const ControlPolynomial &control) {
    if (control.varying)
        return next_float_up(maximum(maximum_component(-segment.residual_minimum.load()),
                                     maximum_component(segment.residual_maximum.load())));
    return next_float_up(
        maximum(maximum_component(control.c[0].load() - segment.heterogeneous_extinction_minimum.load()),
                maximum_component(segment.heterogeneous_extinction_bound.load() - control.c[0].load())));
}

// Shared setup for terminal estimates and streamed realizations. This rate
// samples heterogeneous extinction/residuals only; emission proposals and
// homogeneous extinction must never inflate it. Policies are selected on host.
struct TrackingSegment {
    ControlPolynomial control;
    Var<float> candidate_rate = 0.f;
};
inline TrackingSegment tracking_segment(const Interval &segment, TransmittanceKind estimator, ResidualControl kind,
                                        Var<std::uint32_t> &invalid, float rate_scale = 1.f) {
    if (!(rate_scale >= 1.f) || !std::isfinite(rate_scale))
        throw std::invalid_argument("tracking rate scale must be finite and at least one");
    TrackingSegment result;
    if (estimator == TransmittanceKind::ResidualRatio) result.control.store(control_polynomial(segment, kind));
    if (estimator == TransmittanceKind::ResidualDelta)
        result.control.c[0].store(segment.heterogeneous_extinction_minimum.load());
    result.candidate_rate.store(maximum_component(segment.heterogeneous_extinction_bound.load()));
    if (estimator == TransmittanceKind::ResidualDelta)
        result.candidate_rate.store(
            maximum_component(segment.heterogeneous_extinction_bound.load() - result.control.c[0].load()));
    if (estimator == TransmittanceKind::ResidualRatio)
        if_(result.candidate_rate.load() > 0.f, [&] {
            result.candidate_rate.store(residual_rate(segment, result.control));
            if (rate_scale != 1.f)
                result.candidate_rate.store(next_float_up(rate_scale * result.candidate_rate.load()));
        });
    check_tracking_rate(result.candidate_rate.load(), invalid);
    return result;
}
inline Float3 checked_residual(Walker &walker, const Interval &segment, const ControlPolynomial &control, F position,
                               Var<std::uint32_t> &invalid) {
    const auto extinction = walker.heterogeneous_extinction(position);
    check_extinction(extinction, segment.heterogeneous_extinction_minimum.load(),
                     segment.heterogeneous_extinction_bound.load(), invalid);
    const auto residual = extinction - control.at(position);
    if (control.varying)
        check_residual(residual, segment.residual_minimum.load(), segment.residual_maximum.load(), invalid);
    return residual;
}
} // namespace sowilo::gpu::volume
