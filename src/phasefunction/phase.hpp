#pragma once
#include "core/shader.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::dsl::volume {
inline Float3 safe_divide(Float3 numerator, Float3 denominator) {
    auto component = [&](Float n, Float d) -> Float {
        Var v = 0.f;
        $if (d > 0.f) {
            v = n / d;
        };
        return v;
    };
    return make_float3(component(numerator.x, denominator.x), component(numerator.y, denominator.y),
                       component(numerator.z, denominator.z));
}
// Propagation directions: positive g scatters forward. Stable inverse CDF at g=0.
inline Float phase(Float3 incoming, Float3 outgoing, Float g) {
    const auto c = clamp(dot(incoming, outgoing), -1.f, 1.f);
    Var d = (1.f - g) * (1.f - g) + 2.f * g * (1.f - c);
    $if (g < 0.f) {
        d = (1.f + g) * (1.f + g) - 2.f * g * (1.f + c);
    };
    return (1.f - g) * (1.f + g) / (4.f * pi * d * sqrt(d));
}
inline Float3 sample_phase(Float3 w, Float g, Float u, Float v) {
    const auto t = 2.f * u - 1.f, d = 1.f + g * t;
    const auto c = clamp((t * (1.f + g * g) + .5f * g * (3.f + t * t + g * g * (t * t - 1.f))) / (d * d), -1.f, 1.f);
    const auto s = sqrt(max(1.f - c * c, 0.f)), phi = 2.f * pi * v;
    return normalize_safe(Frame{w}.world(make_float3(s * cos(phi), s * sin(phi), c)), 1e-30f);
}
} // namespace sowilo::dsl::volume
