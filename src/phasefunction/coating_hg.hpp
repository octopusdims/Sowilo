#pragma once
#include "core/dsl_math.hpp"
#include "phasefunction/phase.hpp"

namespace sowilo::dsl::coating {
// Both directions describe propagation, so positive g favors dot(w,wi)>0.
inline Float phase(V3 w, V3 wi, F source_g) {
    const auto g = clamp(source_g, -.99f, .99f);
    const auto denominator = maximum(1.f + g * g - 2.f * g * clamp(dot3(w, wi), -1.f, 1.f), 1e-7f);
    return (1.f - g * g) / (4.f * pi * denominator * sqrt(denominator));
}
inline Float3 sample_phase(V3 w, F source_g, F u, F v) {
    const auto g = clamp(source_g, -.99f, .99f);
    return volume::sample_phase(w, g, u, v);
}
} // namespace sowilo::dsl::coating
