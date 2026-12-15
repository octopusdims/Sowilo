#pragma once
#include "core/shader.hpp"
#include "transport/tracking_common.hpp"
#include "transport/tracking_options.hpp"
#include "transport/traversal.hpp"
#include <cmath>
#include <stdexcept>

namespace sowilo::dsl::volume {
inline Float3 residual_control(const Interval &segment, ResidualControl kind) {
    const auto &lower = segment.heterogeneous_extinction_minimum;
    const auto &selected = kind == ResidualControl::Minimum   ? lower
                           : kind == ResidualControl::Average ? segment.heterogeneous_extinction_average
                                                              : segment.heterogeneous_extinction_control;
    return clamp(selected, lower, segment.heterogeneous_extinction_bound);
}
// A GPU can flush a subnormal difference to zero. Compare the nonnegative
// endpoints before subtracting so only truly constant cells skip sampling.
inline Bool tracking_range(Float upper, Float lower) {
    return (bitcast<std::uint32_t>(upper) & 0x7fffffffu) > (bitcast<std::uint32_t>(lower) & 0x7fffffffu);
}
inline Bool tracking_range(Float3 upper, Float3 lower) {
    return any(tracking_range(upper.x, lower.x), tracking_range(upper.y, lower.y), tracking_range(upper.z, lower.z));
}
inline Float tracking_bound(Float bound) {
    // Round up positive subnormals before taking the RGB maximum or dividing.
    // Preserve zero and leave invalid values for check_tracking_rate.
    const auto bits = bitcast<std::uint32_t>(bound);
    return select(all(bits > 0u, bits < 0x00800000u), 0x1p-126f, bound);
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
    const Float3 upper = segment.heterogeneous_extinction_bound;
    if (estimator == TransmittanceKind::ResidualRatio) {
        const Float3 lower = segment.heterogeneous_extinction_minimum;
        const auto control = residual_control(segment, kind);
        result.control = control;
        const auto varies = spectral_spatial ? tracking_range(upper.x, lower.x) : tracking_range(upper, lower);
        $if (varies) {
            const auto residual = spectral_spatial
                                      ? max(control.x - lower.x, upper.x - control.x)
                                      : max(maximum_component(control - lower), maximum_component(upper - control));
            const auto rate = max(next_float_up(residual), 0x1p-126f);
            result.candidate_rate = rate_scale == 1.f ? rate : next_float_up(rate_scale * rate);
        };
    } else {
        result.candidate_rate = max(tracking_bound(upper.x), max(tracking_bound(upper.y), tracking_bound(upper.z)));
    }
    check_tracking_rate(result.candidate_rate, invalid);
    return result;
}
inline Float3 checked_residual(Walker &walker, const Interval &segment, const Var<runes::float3> &control,
                               Float position, Var<std::uint32_t> &invalid) {
    const auto extinction = walker.heterogeneous_extinction(position);
    check_extinction(extinction, segment.heterogeneous_extinction_minimum, segment.heterogeneous_extinction_bound,
                     invalid);
    const auto residual = extinction - control;

    return residual;
}
inline Coefficients checked_spatial_event(Walker &walker, const Interval &segment, Float position,
                                          Var<std::uint32_t> &invalid) {
    Var varying = runes::float3{};
    auto coefficients = walker.coefficients(position, &varying);
    check_extinction(varying, segment.heterogeneous_extinction_minimum, segment.heterogeneous_extinction_bound,
                     invalid);
    check_majorant(coefficients, segment.extinction_majorant, invalid);
    return coefficients;
}
} // namespace sowilo::dsl::volume
