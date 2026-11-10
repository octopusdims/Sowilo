#pragma once
#include "transport/tracking_common.hpp"
#include "transport/tracking_options.hpp"
#include "transport/traversal.hpp"
#include <cmath>
#include <stdexcept>

namespace sowilo::dsl::volume {
inline Float3 residual_control(const Interval &segment, ResidualControl kind) {
    const auto lower = segment.heterogeneous_extinction_minimum.load();
    const auto bound = segment.heterogeneous_extinction_bound.load();
    const auto selected = kind == ResidualControl::Minimum   ? lower
                          : kind == ResidualControl::Average ? segment.heterogeneous_extinction_average.load()
                                                             : segment.heterogeneous_extinction_control.load();
    return clamp(selected, lower, bound);
}
inline Float residual_rate(const Interval &segment, const Var<runes::float3> &control) {

    return next_float_up(maximum(maximum_component(control.load() - segment.heterogeneous_extinction_minimum.load()),
                                 maximum_component(segment.heterogeneous_extinction_bound.load() - control.load())));
}

// Shared setup for terminal estimates and streamed realizations. This rate
// samples heterogeneous extinction/residuals only; emission proposals and
// homogeneous extinction must never inflate it. Policies are selected on host.
struct TrackingSegment {
    Var<runes::float3> control = runes::float3{};
    Var<float> candidate_rate = 0.f;
};
inline TrackingSegment tracking_segment(const Interval &segment, TransmittanceKind estimator, ResidualControl kind,
                                        Var<std::uint32_t> &invalid, float rate_scale = 1.f,
                                        bool spectral_spatial = false) {
    if (!(rate_scale >= 1.f) || !std::isfinite(rate_scale))
        throw std::invalid_argument("tracking rate scale must be finite and at least one");
    TrackingSegment result;
    if (estimator == TransmittanceKind::ResidualRatio) result.control.store(residual_control(segment, kind));

    result.candidate_rate.store(maximum_component(segment.heterogeneous_extinction_bound.load()));

    if (estimator == TransmittanceKind::ResidualRatio)
        if_(result.candidate_rate.load() > 0.f, [&] {
            if (spectral_spatial) {
                const auto lower = extract<0>(segment.heterogeneous_extinction_minimum.load());
                const auto upper = extract<0>(segment.heterogeneous_extinction_bound.load());
                const auto control = extract<0>(result.control.load());
                result.candidate_rate.store(0.f);
                if_(upper > lower, [&] {
                    const auto residual = maximum(control - lower, upper - control);
                    const auto rate = maximum(next_float_up(residual), 0x1p-126f);
                    result.candidate_rate.store(rate_scale == 1.f ? rate : next_float_up(rate_scale * rate));
                });
            } else {
                result.candidate_rate.store(residual_rate(segment, result.control));
                if (rate_scale != 1.f)
                    result.candidate_rate.store(next_float_up(rate_scale * result.candidate_rate.load()));
            }
        });
    check_tracking_rate(result.candidate_rate.load(), invalid);
    return result;
}
inline Float3 checked_residual(Walker &walker, const Interval &segment, const Var<runes::float3> &control, F position,
                               Var<std::uint32_t> &invalid) {
    const auto extinction = walker.heterogeneous_extinction(position);
    check_extinction(extinction, segment.heterogeneous_extinction_minimum.load(),
                     segment.heterogeneous_extinction_bound.load(), invalid);
    const auto residual = extinction - control.load();

    return residual;
}
inline Coefficients checked_spatial_event(Walker &walker, const Interval &segment, F position,
                                          Var<std::uint32_t> &invalid) {
    Var<runes::float3> varying = runes::float3{};
    auto coefficients = walker.coefficients(position, &varying);
    check_extinction(varying.load(), segment.heterogeneous_extinction_minimum.load(),
                     segment.heterogeneous_extinction_bound.load(), invalid);
    check_majorant(coefficients, segment.extinction_majorant.load(), invalid);
    return coefficients;
}
} // namespace sowilo::dsl::volume
