#pragma once
#include "core/shader.hpp"
#include <numbers>
#include "scene/query/ray_query_types.hpp"
#include "transport/settings.hpp"
#include "core/pcg.hpp"
#include "core/numerical_diagnostics.hpp"

namespace sowilo::dsl::volume {
inline void transmittance_roulette(Var<runes::float3> &tr, Var<std::uint32_t> &state) {
    // Preserve fractional estimates for ordinary rays while avoiding work on
    // nearly opaque connections. Fixed 1/4 survival keeps the conditional mean
    // unchanged without turning ratio tracking back into a binary estimator.
    const auto weight = maximum_component(tr);
    $if (all(weight > 0.f, weight < .05f)) {
        $if (random(state) < .75f) {
            tr = runes::float3{};
        } $else {
            tr *= 4.f;
        };
    };
}
inline Float candidate_from_uniform(Float t, Float rate, Float uniform) {
    const auto step = -log2(max(1.f - uniform, 0x1p-24f)) * std::numbers::ln2_v<float> / rate;
    return max(max(next_float_up(t), 0x1p-126f), t + step);
}
inline Float next_candidate(Float t, Float rate, Var<std::uint32_t> &state) {
    return candidate_from_uniform(t, rate, random(state));
}
inline Float3 exponential(Float3 extinction, Float distance) {
    return make_float3(exp(-extinction.x * distance), exp(-extinction.y * distance), exp(-extinction.z * distance));
}
inline Float absolute_max_component(Float3 value) {
    return maximum_component(make_float3(abs_preserve_negative_zero(value.x), abs_preserve_negative_zero(value.y),
                                         abs_preserve_negative_zero(value.z)));
}
inline Float attenuation_integral(Float extinction, Float distance) {
    const auto x = extinction * distance;
    Var result = distance;
    // Stable at zero extinction; avoid cancellation in 1-exp(-x).
    $if (x < .001f) {
        result = distance * (1.f - x * (.5f - x * (1.f / 6.f - x / 24.f)));
    } $else {
        result = (1.f - exp(-x)) / extinction;
    };
    return result;
}
inline Float3 attenuation_integral(Float3 extinction, Float distance) {
    return make_float3(attenuation_integral(extinction.x, distance), attenuation_integral(extinction.y, distance),
                       attenuation_integral(extinction.z, distance));
}
inline void spectral_homogeneous_segment(Float extinction, Float source, Float distance, Var<runes::float3> &beta,
                                         Var<runes::float3> *emitted) {
    const auto incident = beta.x;
    if (emitted) *emitted += (incident * source * attenuation_integral(extinction, distance));
    beta = Float3{incident * exp(-extinction * distance)};
}
inline void tracking_failure(Var<std::uint32_t> &invalid, NumericalFailure reason) {
    if constexpr (numerical_checks) invalid |= volume_failure_flag | failure_bit(reason);
}
inline void check_interval(Float begin, Float end, Var<std::uint32_t> &invalid) {
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeInterval, any(!(end > begin), !isfinite(end)));
}
inline void check_tracking_rate(Float rate, Var<std::uint32_t> &invalid) {
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal, any(!(rate >= 0.f), !isfinite(rate)));
}
inline void check_extinction(Float3 extinction, Float3 lower, Float3 upper, Var<std::uint32_t> &invalid) {
    // Invalid bounds fail the render; never repair a Monte Carlo weight by clamping.
    if constexpr (numerical_checks)
        $if (!finite3(extinction)) {
            tracking_failure(invalid, NumericalFailure::VolumeExtinctionNonFinite);
        } $else {
            $if (any(maximum_component(extinction - upper) > 0.f, maximum_component(lower - extinction) > 0.f)) {
                tracking_failure(invalid, NumericalFailure::VolumeExtinctionBounds);
            };
        };
}
inline void check_tracking_weight(Float3 value, Var<std::uint32_t> &invalid) {
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeWeightNonFinite, !finite3(value));
}
inline void check_majorant(const Coefficients &c, Float m, Var<std::uint32_t> &invalid) {
    // Uploaded nonnegative coefficients guarantee scattering <= extinction.
    check_extinction(c.extinction, Float3{0.f}, Float3{m}, invalid);
}
inline Float3 transmittance_event_weight(Float3 residual, Float rate, Var<std::uint32_t> &state,
                                         TransmittanceKind estimator) {
    // Requires a checked positive rate. Direct division stays finite for dilute
    // media; negative residuals legitimately produce weights greater than one.
    Var weight = make_float3(1.f - residual.x / rate, 1.f - residual.y / rate, 1.f - residual.z / rate);
    if (estimator == TransmittanceKind::Delta) {
        const auto u = random(state);
        weight = make_float3(cast<float>(u < weight.x), cast<float>(u < weight.y), cast<float>(u < weight.z));
    }
    return weight;
}
} // namespace sowilo::dsl::volume
