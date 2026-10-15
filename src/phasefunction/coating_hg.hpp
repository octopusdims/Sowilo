#pragma once
#include "core/dsl_math.hpp"

namespace sowilo::gpu::coating {
// Both directions describe propagation, so positive g favors dot(w,wi)>0.
inline Float phase(V3 w, V3 wi, F source_g) {
    const auto g = clamp(source_g, -.99f, .99f);
    const auto denominator = maximum(1.f + g * g - 2.f * g * clamp(dot3(w, wi), -1.f, 1.f), 1e-7f);
    return (1.f - g * g) / (4.f * pi * denominator * sqrt(denominator));
}
inline Float3 sample_phase(V3 w, F source_g, F u, F v) {
    const auto g = clamp(source_g, -.99f, .99f);
    // Algebraic inverse CDF with no subtraction/division by g near isotropy.
    const auto t = 2.f * u - 1.f, denominator = 1.f + g * t;
    const auto cosine = clamp(
        (t * (1.f + g * g) + .5f * g * (3.f + t * t + g * g * (t * t - 1.f))) / (denominator * denominator), -1.f, 1.f);
    const auto sine = sqrt(maximum(1.f - cosine * cosine, 0.f)), phi = 2.f * pi * v;
    return normalized(Frame{w}.world(make_float3(sine * cos(phi), sine * sin(phi), cosine)));
}
} // namespace sowilo::gpu::coating
