#pragma once
#include "core/math.hpp"
#include <algorithm>
#include <numbers>

namespace sowilo {
enum class FilterKind { Box, Tent, Gaussian, Mitchell };
struct FilterSettings {
    FilterKind kind{FilterKind::Box};
    float radius{.5f}, alpha{2.f}, b{1.f / 3.f}, c{1.f / 3.f};
};
inline void validate_filter(const FilterSettings &f) {
    if (f.kind != FilterKind::Box && f.kind != FilterKind::Tent && f.kind != FilterKind::Gaussian &&
        f.kind != FilterKind::Mitchell)
        throw std::invalid_argument("unknown reconstruction filter");
    if (!std::isfinite(f.radius) || f.radius < .001f || f.radius > 16)
        throw std::invalid_argument("filter radius must be in [0.001,16]");
    if (f.kind == FilterKind::Gaussian && (!std::isfinite(f.alpha) || f.alpha < .001f || f.alpha > 64))
        throw std::invalid_argument("Gaussian filter alpha must be in [0.001,64]");
    if (f.kind == FilterKind::Mitchell &&
        (!std::isfinite(f.b) || !std::isfinite(f.c) || f.b < 0 || f.b > 1 || f.c < 0 || f.c > 1))
        throw std::invalid_argument("Mitchell filter B/C must be in [0,1]");
}
inline double filter_value(const FilterSettings &f, double x) {
    x = std::abs(x);
    if (x >= f.radius) return 0;
    switch (f.kind) {
    case FilterKind::Box:
        return 1;
    case FilterKind::Tent:
        return f.radius - x;
    case FilterKind::Gaussian: {
        const double q = f.alpha * double(f.radius) * f.radius, u = x / f.radius;
        return std::exp(-q * u * u) * (-std::expm1(-q * (1 - u * u))) / q;
    }
    case FilterKind::Mitchell: {
        x = 2 * x / f.radius;
        const double b = f.b, c = f.c;
        return x > 1
                   ? ((-b - 6 * c) * x * x * x + (6 * b + 30 * c) * x * x + (-12 * b - 48 * c) * x + 8 * b + 24 * c) / 6
                   : ((12 - 9 * b - 6 * c) * x * x * x + (-18 + 12 * b + 6 * c) * x * x + 6 - 2 * b) / 6;
    }
    }
    throw std::invalid_argument("unknown reconstruction filter");
}
inline double filter_integral(const FilterSettings &f) {
    const double r = f.radius;
    if (f.kind == FilterKind::Box) return 2 * r;
    if (f.kind == FilterKind::Tent) return r * r;
    if (f.kind == FilterKind::Mitchell) return r / 2;
    const double q = f.alpha * r * r;
    // Scale the Gaussian by 1/q (which cancels in normalization), avoiding
    // cancellation when it approaches the compact quadratic kernel.
    if (q < .01) return r * (4. / 3 - q * (4. / 5 - q * (2. / 7 - q * (2. / 27 - q / 66))));
    return r * (std::sqrt(std::numbers::pi / q) * std::erf(std::sqrt(q)) - 2 * std::exp(-q)) / q;
}
} // namespace sowilo
