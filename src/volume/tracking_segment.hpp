#pragma once
#include "volume/tracking_common.hpp"
#include "volume/traversal.hpp"
#include <cmath>
#include <stdexcept>

namespace sowilo::gpu::volume {
inline Float3 residual_control(const Interval &segment, ResidualControl kind) {
    const auto lower = segment.heterogeneous_extinction_minimum;
    const auto bound = segment.heterogeneous_extinction_bound;
    const auto selected = kind == ResidualControl::Minimum   ? lower
                          : kind == ResidualControl::Average ? segment.heterogeneous_extinction_average
                                                             : segment.heterogeneous_extinction_control;
    auto channel = [](F lo, F value, F hi) { return minimum(hi, maximum(lo, value)); };
    return make_float3(channel(extract<0>(lower), extract<0>(selected), extract<0>(bound)),
                       channel(extract<1>(lower), extract<1>(selected), extract<1>(bound)),
                       channel(extract<2>(lower), extract<2>(selected), extract<2>(bound)));
}
inline ControlPolynomial control_polynomial(const Interval &segment, ResidualControl kind) {
    if (segment.polynomial.varying && kind == ResidualControl::Paper) return segment.polynomial;
    ControlPolynomial result;
    result.c[0] = residual_control(segment, kind);
    return result;
}
inline Float residual_rate(const Interval &segment, const ControlPolynomial &control) {
    if (control.varying)
        return next_float_up(
            maximum(maximum_component(-segment.residual_minimum), maximum_component(segment.residual_maximum)));
    return next_float_up(maximum(maximum_component(control.c[0] - segment.heterogeneous_extinction_minimum),
                                 maximum_component(segment.heterogeneous_extinction_bound - control.c[0])));
}

// Shared setup for terminal estimates and streamed realizations. This rate
// samples heterogeneous extinction/residuals only; emission proposals and
// homogeneous extinction must never inflate it. Policies are selected on host.
struct TrackingSegment {
    ControlPolynomial control;
    Float candidate_rate = 0.f;
};
inline TrackingSegment tracking_segment(const Interval &segment, TransmittanceKind estimator, ResidualControl kind,
                                        UInt &invalid, float rate_scale = 1.f) {
    if (!(rate_scale >= 1.f) || !std::isfinite(rate_scale))
        throw std::invalid_argument("tracking rate scale must be finite and at least one");
    TrackingSegment result;
    if (estimator == TransmittanceKind::ResidualRatio) result.control = control_polynomial(segment, kind);
    if (estimator == TransmittanceKind::ResidualDelta) result.control.c[0] = segment.heterogeneous_extinction_minimum;
    result.candidate_rate = maximum_component(segment.heterogeneous_extinction_bound);
    if (estimator == TransmittanceKind::ResidualDelta)
        result.candidate_rate = maximum_component(segment.heterogeneous_extinction_bound - result.control.c[0]);
    if (estimator == TransmittanceKind::ResidualRatio)
        if_(result.candidate_rate > 0.f, [&] {
            result.candidate_rate = residual_rate(segment, result.control);
            if (rate_scale != 1.f) result.candidate_rate = next_float_up(rate_scale * result.candidate_rate);
        });
    check_tracking_rate(result.candidate_rate, invalid);
    return result;
}
inline Float3 checked_residual(Walker &walker, const Interval &segment, const ControlPolynomial &control, F position,
                               UInt &invalid) {
    const auto extinction = walker.heterogeneous_extinction(position);
    check_extinction(extinction, segment.heterogeneous_extinction_minimum, segment.heterogeneous_extinction_bound,
                     invalid);
    const auto residual = extinction - control.at(position);
    if (control.varying) check_residual(residual, segment.residual_minimum, segment.residual_maximum, invalid);
    return residual;
}
} // namespace sowilo::gpu::volume
