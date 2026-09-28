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
        Float x = 0.f;
        if_else(
            u < .5f, [&] { x = s.radius * (sqrt(2.f * u) - 1.f); },
            [&] { x = s.radius * (1.f - sqrt(2.f - 2.f * u)); });
        return {Float{.5f + x}, Float{1.f}};
    }
    Float sign = 1.f, draw = 2.f * u - 1.f;
    if_(u < .5f, [&] {
        sign = -1.f;
        draw = 1.f - 2.f * u;
    });
    draw = minimum(draw, 0x1.fffffep-1f);
    UInt lo = 0u, hi = GpuFilter::bins;
    while_([&] { return hi - lo > 1u; },
           [&] {
               const auto mid = (lo + hi) / 2u;
               if_else(draw < filter.cdf->read(mid), [&] { hi = mid; }, [&] { lo = mid; });
           });
    const auto start = filter.cdf->read(lo), mass = filter.cdf->read(lo + 1u) - start;
    const auto x = (cast<float>(lo) + (draw - start) / mass) * (s.radius / GpuFilter::bins);
    Float value = 0.f;
    if (s.kind == FilterKind::Gaussian) {
        const auto q = s.alpha * s.radius * s.radius;
        const auto relative = x / s.radius, h = maximum(1.f - relative * relative, 0.f), t = q * h;
        Float factor = 0.f;
        if_else(
            t < .01f, [&] { factor = h * (1.f - t * (.5f - t * (1.f / 6.f - t / 24.f))); },
            [&] { factor = (1.f - exp(-t)) / q; });
        value = exp(-s.alpha * x * x) * factor;
    } else {
        const auto t = 2.f * x / s.radius;
        if_else(
            t > 1.f,
            [&] {
                value = ((-s.b - 6 * s.c) * t * t * t + (6 * s.b + 30 * s.c) * t * t + (-12 * s.b - 48 * s.c) * t +
                         8 * s.b + 24 * s.c) /
                        6.f;
            },
            [&] {
                value = ((12 - 9 * s.b - 6 * s.c) * t * t * t + (-18 + 12 * s.b + 6 * s.c) * t * t + 6 - 2 * s.b) / 6.f;
            });
    }
    const auto density = mass * (GpuFilter::bins / (2.f * s.radius));
    return {Float{.5f + sign * x}, Float{value / (density * filter.integral)}};
}
} // namespace sowilo::gpu
