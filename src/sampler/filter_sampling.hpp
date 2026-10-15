#pragma once
#include "film/filter.hpp"
#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include <numbers>

namespace sowilo {
struct GpuFilter {
    FilterSettings settings;
    // Unit interval CDF on the positive half of an even kernel.
    runes::Buffer<float> cdf;
    float integral{1.f};
    static constexpr unsigned bins = 1024;
};
inline GpuFilter prepare_filter(const runes::Device &device, const FilterSettings &settings) {
    validate_filter(settings);
    GpuFilter result{settings};
    if (settings.kind == FilterKind::Box || settings.kind == FilterKind::Tent) return result;
    const double r = settings.radius;
    const double integral = filter_integral(settings);
    result.integral = static_cast<float>(integral);
    std::vector<float> cdf(GpuFilter::bins + 1);
    double sum = 0;
    for (unsigned i = 0; i < GpuFilter::bins; ++i) {
        // A small uniform mixture maintains support around negative-lobe zeros.
        sum += std::abs(filter_value(settings, (i + .5) * r / GpuFilter::bins)) + integral / r * 1e-4;
        cdf[i + 1] = static_cast<float>(sum);
    }
    for (auto &value : cdf) value = static_cast<float>(value / sum);
    cdf.back() = 1.f;
    result.cdf = check_gpu(device.create_buffer<float>(cdf));
    return result;
}
} // namespace sowilo

namespace sowilo::gpu {
struct FilterSample {
    Float offset, weight;
};
inline FilterSample sample_filter(const GpuFilter &filter, F u) {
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
    Var<std::uint32_t> lo = 0u, hi = GpuFilter::bins;
    while_([&] { return hi.load() - lo.load() > 1u; },
           [&] {
               const auto mid = (lo.load() + hi.load()) / 2u;
               if_else(draw.load() < filter.cdf->read(mid), [&] { hi.store(mid); }, [&] { lo.store(mid); });
           });
    const auto start = filter.cdf->read(lo.load()), mass = filter.cdf->read(lo.load() + 1u) - start;
    const auto x = (cast<float>(lo.load()) + (draw.load() - start) / mass) * (s.radius / GpuFilter::bins);
    Var<float> value = 0.f;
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
    const auto density = mass * (GpuFilter::bins / (2.f * s.radius));
    return {Float{.5f + sign.load() * x}, Float{value.load() / (density * filter.integral)}};
}
} // namespace sowilo::gpu
