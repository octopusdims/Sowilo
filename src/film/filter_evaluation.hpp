#pragma once
#include "core/shader.hpp"
#include "film/filter.hpp"
#include "core/dsl_math.hpp"
namespace sowilo::dsl {
// Positive-half kernel, with the caller guaranteeing 0 <= x <= radius. Kept
// separately so sampling retains exactly its original arithmetic and IR.
inline void evaluate_filter_positive(const FilterSettings &s, Float x, Var<float> &value) {
    if (s.kind == FilterKind::Box) {
        value = 1.f;
        return;
    }
    if (s.kind == FilterKind::Tent) {
        value = s.radius - x;
        return;
    }
    if (s.kind == FilterKind::Gaussian) {
        const auto q = s.alpha * s.radius * s.radius;
        const auto relative = x / s.radius, h = max(1.f - relative * relative, 0.f), t = q * h;
        Var factor = 0.f;
        $if (t < .01f) {
            factor = h * (1.f - t * (.5f - t * (1.f / 6.f - t / 24.f)));
        } $else {
            factor = (1.f - exp(-t)) / q;
        };
        value = exp(-s.alpha * x * x) * factor;
    } else {
        const auto t = 2.f * x / s.radius;
        $if (t > 1.f) {
            value = ((-s.b - 6 * s.c) * t * t * t + (6 * s.b + 30 * s.c) * t * t + (-12 * s.b - 48 * s.c) * t +
                     8 * s.b + 24 * s.c) /
                    6.f;
        } $else {
            value = ((12 - 9 * s.b - 6 * s.c) * t * t * t + (-18 + 12 * s.b + 6 * s.c) * t * t + 6 - 2 * s.b) / 6.f;
        };
    }
}
inline Float filter_value(const FilterSettings &settings, Float coordinate) {
    validate_filter(settings);
    const auto x = abs_preserve_negative_zero(coordinate);
    Var value = 0.f;
    $if (x < settings.radius) {
        evaluate_filter_positive(settings, x, value);
    };
    return value;
}
} // namespace sowilo::dsl
