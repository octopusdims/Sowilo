#pragma once
#include "core/math.hpp"
#include <limits>

namespace sowilo {
namespace detail {
// Each product of two finite FP32 coordinates is exact and finite in FP64.
// Error-free TwoSum expansion then preserves cancellation across all six
// determinant terms, even when subtracting positions would lose small edges.
inline bool zero_projected_area(double ax, double ay, double bx, double by, double cx, double cy) {
    const std::array terms{ax * by, -ay * bx, bx * cy, -by * cx, cx * ay, -cy * ax};
    double determinant = 0., magnitude = 0.;
    for (double term : terms) {
        determinant += term;
        magnitude += std::abs(term);
    }
    // Products of FP32 inputs are exact in FP64. This conservative bound
    // covers rounding in both six-term sums; ambiguous cancellation still
    // uses the original error-free expansion below, never an area epsilon.
    if (std::abs(determinant) > 16. * std::numeric_limits<double>::epsilon() * magnitude) return false;
    std::array<double, 6> expansion{};
    unsigned count = 0;
    for (double term : terms) {
        std::array<double, 6> next{};
        unsigned size = 0;
        for (unsigned i = 0; i < count; ++i) {
            const double value = expansion[i];
            const double sum = term + value;
            const double virtual_value = sum - term;
            const double virtual_term = sum - virtual_value;
            const double error = (term - virtual_term) + (value - virtual_value);
            if (error != 0.) next[size++] = error;
            term = sum;
        }
        next[size++] = term;
        expansion = next;
        count = size;
    }
    for (unsigned i = 0; i < count; ++i)
        if (expansion[i] != 0.) return false;
    return true;
}

} // namespace detail
inline bool degenerate_triangle(Vec3 a, Vec3 b, Vec3 c) {
    return detail::zero_projected_area(a[0], a[1], b[0], b[1], c[0], c[1]) &&
           detail::zero_projected_area(a[1], a[2], b[1], b[2], c[1], c[2]) &&
           detail::zero_projected_area(a[2], a[0], b[2], b[0], c[2], c[0]);
}
} // namespace sowilo
