#pragma once
#include "volume/density_sampling.hpp"
#include "sampling/pcg.hpp"

namespace sowilo::gpu::volume {
inline Float random(UInt &state) {
    return cast<float>(sampling::pcg_step(state) >> 8u) * 0x1p-24f;
}
inline void transmittance_roulette(Float3 &tr, UInt &state) {
    // Preserve fractional estimates for ordinary rays while avoiding work on
    // nearly opaque connections. Fixed 1/4 survival keeps the conditional mean
    // unchanged without turning ratio tracking back into a binary estimator.
    const auto weight = maximum_component(tr);
    if_((weight > 0.f) & (weight < .05f), [&] {
        if_else(random(state) < .75f, [&] { tr = runes::float3{}; }, [&] { tr = scale(tr,4.f); });
    });
}
inline Float next_candidate(F t, F majorant, UInt &state) {
    const auto step = -log2(maximum(1.f-random(state),0x1p-24f)) * .6931471805599453f / majorant;
    return maximum(maximum(next_float_up(t),0x1p-126f),t+step);
}
inline Float3 exponential(V3 extinction, F distance) {
    return make_float3(exp(-extract<0>(extinction) * distance), exp(-extract<1>(extinction) * distance),
                       exp(-extract<2>(extinction) * distance));
}
inline Float3 attenuation_integral(V3 extinction, F distance) {
    auto integrate = [&](F s) {
        const auto x = s*distance;
        Float result = distance;
        // Stable at zero extinction; avoid cancellation in 1-exp(-x).
        if_else(x < .001f, [&] { result = distance*(1.f-x*(.5f-x*(1.f/6.f-x/24.f))); },
            [&] { result = (1.f-exp(-x))/s; });
        return result;
    };
    return make_float3(integrate(extract<0>(extinction)),integrate(extract<1>(extinction)),integrate(extract<2>(extinction)));
}
inline void check_majorant(const Coefficients &c, F m, UInt &invalid) {
    // A violated bound is a failed render, never a clamped or biased estimator.
    // Uploaded nonnegative coefficients guarantee scattering <= extinction;
    // checking scattering again would also retain unused shadow-path work.
    if_(!finite3(c.extinction) | (maximum_component(c.extinction) > m), [&] { invalid = 2u; });
}
} // namespace sowilo::gpu::volume
