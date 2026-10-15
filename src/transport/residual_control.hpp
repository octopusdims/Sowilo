#pragma once
#include <algorithm>
#include <cmath>

namespace sowilo {
// Novak et al. (2014), Section 5.1, gamma = 2. The temporary rate is
// maximum-minimum; the tracking rate must be recomputed after choosing c.
inline double residual_control(double minimum, double average, double maximum, double diagonal) {
    const double range = maximum - minimum;
    if (range == 0. || average == minimum) return average;
    const double exponent = std::log(2.) / (diagonal * range);
    // Test the clamp first, avoiding overflow of expm1 in dilute/tiny cells.
    if (exponent >= std::log1p((average - minimum) / range)) return average;
    return std::clamp(minimum + range * std::expm1(exponent), minimum, average);
}
} // namespace sowilo
