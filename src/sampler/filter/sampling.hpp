#pragma once
#include "core/shader.hpp"
#include "sampler/filter/distribution.hpp"
#include "film/filter_evaluation.hpp"

namespace sowilo::dsl {
struct FilterSample {
    Float offset, weight;
};
inline FilterSample sample_filter(const FilterDistribution &filter, Float u) {
    const auto &s = filter.settings;
    if (s.kind == FilterKind::Box) {
        if (s.radius == .5f) return {Float{u}, Float{1.f}};
        return {Float{.5f + (2.f * u - 1.f) * s.radius}, Float{1.f}};
    }
    if (s.kind == FilterKind::Tent) {
        Var x = 0.f;
        $if (u < .5f) {
            x = s.radius * (sqrt(2.f * u) - 1.f);
        } $else {
            x = s.radius * (1.f - sqrt(2.f - 2.f * u));
        };
        return {Float{.5f + x}, Float{1.f}};
    }
    Var sign = 1.f, draw = 2.f * u - 1.f;
    $if (u < .5f) {
        sign = -1.f;
        draw = 1.f - 2.f * u;
    };
    draw = minimum(draw, 0x1.fffffep-1f);
    Var lo = 0u, hi = FilterDistribution::bins;
    $while (hi - lo > 1u) {
        const auto mid = (lo + hi) / 2u;
        $if (draw < filter.cdf->read(mid)) {
            hi = mid;
        } $else {
            lo = mid;
        };
    };
    const auto start = filter.cdf->read(lo), mass = filter.cdf->read(lo + 1u) - start;
    const auto x = (cast<float>(lo) + (draw - start) / mass) * (s.radius / FilterDistribution::bins);
    Var value = 0.f;
    evaluate_filter_positive(s, x, value);
    const auto density = mass * (FilterDistribution::bins / (2.f * s.radius));
    return {Float{.5f + sign * x}, Float{value / (density * filter.integral)}};
}
} // namespace sowilo::dsl
