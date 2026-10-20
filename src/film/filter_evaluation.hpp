#pragma once
#include "film/filter.hpp"
#include "core/dsl_math.hpp"
namespace sowilo::dsl {
// Positive-half kernel, with the caller guaranteeing 0 <= x <= radius. Kept
// separately so sampling retains exactly its original arithmetic and IR.
inline void evaluate_filter_positive(const FilterSettings &s, F x, Var<float> &value) {
    if (s.kind == FilterKind::Box) { value.store(1.f); return; }
    if (s.kind == FilterKind::Tent) { value.store(s.radius - x); return; }
    if (s.kind == FilterKind::Gaussian) {
        const auto q = s.alpha * s.radius * s.radius;
        const auto relative = x / s.radius, h = maximum(1.f - relative * relative, 0.f), t = q * h;
        Var<float> factor = 0.f;
        if_else(
            t < .01f, [&] { factor.store(h * (1.f - t * (.5f - t * (1.f / 6.f - t / 24.f)))); },
            [&] { factor.store((1.f - exp(-t)) / q); });
        value.store(exp(-s.alpha * x * x) * factor.load());
    } else {
        const auto t = 2.f * x / s.radius;
        if_else(
            t > 1.f,
            [&] {
                value.store(((-s.b - 6 * s.c) * t * t * t + (6 * s.b + 30 * s.c) * t * t + (-12 * s.b - 48 * s.c) * t +
                             8 * s.b + 24 * s.c) /
                            6.f);
            },
            [&] {
                value.store(((12 - 9 * s.b - 6 * s.c) * t * t * t + (-18 + 12 * s.b + 6 * s.c) * t * t + 6 - 2 * s.b) /
                            6.f);
            });
    }
}
inline Float filter_value(const FilterSettings &settings, F coordinate) {
    validate_filter(settings);
    const auto x = absolute(coordinate);
    Var<float> value = 0.f;
    if_(x < settings.radius, [&] { evaluate_filter_positive(settings, x, value); });
    return value.load();
}
} // namespace sowilo::dsl
