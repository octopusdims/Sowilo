#pragma once
#include <numbers>
#include "volume/ray_query_types.hpp"
#include "core/render_settings.hpp"
#include "sampling/pcg.hpp"
#include "core/numerical_diagnostics.hpp"

namespace sowilo::gpu::volume {
inline Float open_random(Var<std::uint32_t> &state) {
    return (cast<float>(sampling::pcg_step(state) >> 9u) + .5f) * 0x1p-23f;
}
inline void transmittance_roulette(Var<runes::float3> &tr, Var<std::uint32_t> &state) {
    // Preserve fractional estimates for ordinary rays while avoiding work on
    // nearly opaque connections. Fixed 1/4 survival keeps the conditional mean
    // unchanged without turning ratio tracking back into a binary estimator.
    const auto weight = maximum_component(tr.load());
    if_((weight > 0.f) & (weight < .05f), [&] {
        if_else(random(state) < .75f, [&] { tr.store(runes::float3{}); }, [&] { tr.store(scale(tr.load(), 4.f)); });
    });
}
inline Float candidate_from_uniform(F t, F rate, F uniform) {
    const auto step = -log2(maximum(1.f - uniform, 0x1p-24f)) * std::numbers::ln2_v<float> / rate;
    return maximum(maximum(next_float_up(t), 0x1p-126f), t + step);
}
inline Float next_candidate(F t, F rate, Var<std::uint32_t> &state) {
    return candidate_from_uniform(t, rate, random(state));
}
inline Float3 exponential(V3 extinction, F distance) {
    return make_float3(exp(-extract<0>(extinction) * distance), exp(-extract<1>(extinction) * distance),
                       exp(-extract<2>(extinction) * distance));
}
inline Float absolute_max_component(V3 value) {
    return maximum_component(
        make_float3(absolute(extract<0>(value)), absolute(extract<1>(value)), absolute(extract<2>(value))));
}
inline Float3 attenuation_integral(V3 extinction, F distance) {
    auto integrate = [&](F s) {
        const auto x = s * distance;
        Var<float> result = distance;
        // Stable at zero extinction; avoid cancellation in 1-exp(-x).
        if_else(
            x < .001f, [&] { result.store(distance * (1.f - x * (.5f - x * (1.f / 6.f - x / 24.f)))); },
            [&] { result.store((1.f - exp(-x)) / s); });
        return result.load();
    };
    return make_float3(integrate(extract<0>(extinction)), integrate(extract<1>(extinction)),
                       integrate(extract<2>(extinction)));
}
inline void tracking_failure(Var<std::uint32_t> &invalid, NumericalFailure reason) {
    if constexpr (numerical_checks) invalid.store(invalid.load() | volume_failure_flag | failure_bit(reason));
}
inline void check_interval(F begin, F end, Var<std::uint32_t> &invalid) {
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeInterval, !(end > begin) | !isfinite(end));
}
inline void check_tracking_rate(F rate, Var<std::uint32_t> &invalid) {
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal, !(rate >= 0.f) | !isfinite(rate));
}
inline void check_extinction(V3 extinction, V3 lower, V3 upper, Var<std::uint32_t> &invalid) {
    // Invalid bounds fail the render; never repair a Monte Carlo weight by clamping.
    if constexpr (numerical_checks)
        if_else(
            !finite3(extinction), [&] { tracking_failure(invalid, NumericalFailure::VolumeExtinctionNonFinite); },
            [&] {
                if_((maximum_component(extinction - upper) > 0.f) | (maximum_component(lower - extinction) > 0.f),
                    [&] { tracking_failure(invalid, NumericalFailure::VolumeExtinctionBounds); });
            });
}
inline void check_residual(V3 residual, V3 lower, V3 upper, Var<std::uint32_t> &invalid) {
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeResidualBounds,
                                !finite3(residual) | (maximum_component(residual - upper) > 0.f) |
                                    (maximum_component(lower - residual) > 0.f));
}
inline void check_tracking_weight(V3 value, Var<std::uint32_t> &invalid) {
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeWeightNonFinite, !finite3(value));
}
inline void check_majorant(const Coefficients &c, F m, Var<std::uint32_t> &invalid) {
    // Uploaded nonnegative coefficients guarantee scattering <= extinction.
    check_extinction(c.extinction.load(), Float3{runes::float3{}}, splat(m), invalid);
}
inline Float3 transmittance_event_weight(V3 residual, F rate, Var<std::uint32_t> &state, TransmittanceKind estimator) {
    // Requires a checked positive rate. Direct division stays finite for dilute
    // media; negative residuals legitimately produce weights greater than one.
    Var<runes::float3> weight = make_float3(1.f - extract<0>(residual) / rate, 1.f - extract<1>(residual) / rate,
                                            1.f - extract<2>(residual) / rate);
    if (estimator == TransmittanceKind::Delta || estimator == TransmittanceKind::ResidualDelta) {
        const auto u = random(state);
        weight.store(make_float3(cast<float>(u < extract<0>(weight.load())), cast<float>(u < extract<1>(weight.load())),
                                 cast<float>(u < extract<2>(weight.load()))));
    }
    return weight.load();
}
} // namespace sowilo::gpu::volume
