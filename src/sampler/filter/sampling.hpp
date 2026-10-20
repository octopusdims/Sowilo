#pragma once
#include "sampler/filter/distribution.hpp"
#include "film/filter_evaluation.hpp"

namespace sowilo::dsl {
struct FilterSample {
    Float offset, weight;
};
inline FilterSample sample_filter(const FilterDistribution &filter, F u) {
    const auto &s = filter.settings;
    if (s.kind == FilterKind::Box) {
        if (s.radius == .5f) return {Float{u}, Float{1.f}};
        return {Float{.5f + (2.f * u - 1.f) * s.radius}, Float{1.f}};
    }
    if (s.kind == FilterKind::Tent) {
        Var<float> x = 0.f;
        if_else(
            u < .5f, [&] { x.store(s.radius * (sqrt(2.f * u) - 1.f)); },
            [&] { x.store(s.radius * (1.f - sqrt(2.f - 2.f * u))); });
        return {Float{.5f + x.load()}, Float{1.f}};
    }
    Var<float> sign = 1.f, draw = 2.f * u - 1.f;
    if_(u < .5f, [&] {
        sign.store(-1.f);
        draw.store(1.f - 2.f * u);
    });
    draw.store(minimum(draw.load(), 0x1.fffffep-1f));
    Var<std::uint32_t> lo = 0u, hi = FilterDistribution::bins;
    while_([&] { return hi.load() - lo.load() > 1u; },
           [&] {
               const auto mid = (lo.load() + hi.load()) / 2u;
               if_else(draw.load() < filter.cdf->read(mid), [&] { hi.store(mid); }, [&] { lo.store(mid); });
           });
    const auto start = filter.cdf->read(lo.load()), mass = filter.cdf->read(lo.load() + 1u) - start;
    const auto x = (cast<float>(lo.load()) + (draw.load() - start) / mass) * (s.radius / FilterDistribution::bins);
    Var<float> value = 0.f;
    evaluate_filter_positive(s, x, value);
    const auto density = mass * (FilterDistribution::bins / (2.f * s.radius));
    return {Float{.5f + sign.load() * x}, Float{value.load() / (density * filter.integral)}};
}
} // namespace sowilo::dsl
