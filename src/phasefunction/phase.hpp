#pragma once
#include "core/dsl_math.hpp"

namespace sowilo::gpu::volume {
inline Float3 safe_divide(V3 numerator, V3 denominator) {
    auto component = [&](F n, F d) {
        Var<float> v = 0.f;
        if_(d > 0.f, [&] { v.store(n / d); });
        return v.load();
    };
    return make_float3(component(extract<0>(numerator), extract<0>(denominator)),
                       component(extract<1>(numerator), extract<1>(denominator)),
                       component(extract<2>(numerator), extract<2>(denominator)));
}
// Propagation directions: positive g scatters forward. Stable inverse CDF at g=0.
inline Float phase(V3 incoming, V3 outgoing, F g) {
    const auto c = clamp(dot3(incoming, outgoing), -1.f, 1.f);
    Var<float> d = (1.f - g) * (1.f - g) + 2.f * g * (1.f - c);
    if_(g < 0.f, [&] { d.store((1.f + g) * (1.f + g) - 2.f * g * (1.f + c)); });
    return (1.f - g) * (1.f + g) / (4.f * pi * d.load() * sqrt(d.load()));
}
inline Float3 sample_phase(V3 w, F g, F u, F v) {
    const auto t = 2.f * u - 1.f, d = 1.f + g * t;
    const auto c = clamp((t * (1.f + g * g) + .5f * g * (3.f + t * t + g * g * (t * t - 1.f))) / (d * d), -1.f, 1.f);
    const auto s = sqrt(maximum(1.f - c * c, 0.f)), phi = 2.f * pi * v;
    return normalized(Frame{w}.world(make_float3(s * cos(phi), s * sin(phi), c)));
}
} // namespace sowilo::gpu::volume
