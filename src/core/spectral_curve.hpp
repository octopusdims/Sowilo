#pragma once

#include "core/math.hpp"
#include "core/spectrum.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sowilo {

inline constexpr float spectral_lambda_min_nm = 360.f;
inline constexpr float spectral_lambda_max_nm = 830.f;
inline constexpr float spectral_lambda_span_nm = spectral_lambda_max_nm - spectral_lambda_min_nm;
inline constexpr float spectral_cie_step_nm = 5.f;

// Piecewise linear in wavelength (nm), with zero support outside the knots.
struct SpectralCurve {
    std::vector<runes::float2> knots;
};

struct SpectralCurveRef {
    std::uint32_t offset{}, count{};
};

inline void validate_spectral_curve(const SpectralCurve &curve) {
    if (curve.knots.size() < 2 || curve.knots.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("spectral curve requires between 2 and UINT32_MAX knots");
    float previous = 0.f;
    for (const auto &knot : curve.knots) {
        if (!finite(knot) || knot[0] < spectral_lambda_min_nm || knot[0] > spectral_lambda_max_nm ||
            knot[0] <= previous || knot[1] < 0.f)
            throw std::invalid_argument(
                "spectral knots require increasing wavelengths in [360,830] nm and finite nonnegative values");
        previous = knot[0];
    }
}

[[nodiscard]] inline float spectral_curve_maximum(const SpectralCurve &curve) {
    float result = 0.f;
    for (const auto &knot : curve.knots) result = std::max(result, knot[1]);
    return result;
}

inline constexpr double spectral_cie_y_integral = [] {
    double sum = 0.;
    for (std::size_t i = 1; i < cie.size(); ++i) sum += spectral_cie_step_nm * (cie[i - 1][1] + cie[i][1]) / 2.;
    return sum;
}();

// Exact integral of two piecewise-linear interpolants over their common support.
[[nodiscard]] inline double spectral_curve_luminance(const SpectralCurve &curve) {
    validate_spectral_curve(curve);
    double integral = 0.;
    std::size_t i = 1, j = 1;
    while (i < curve.knots.size() && j < cie.size()) {
        const auto &a = curve.knots[i - 1], &b = curve.knots[i];
        const double x0 = spectral_lambda_min_nm + spectral_cie_step_nm * (j - 1);
        const double x1 = x0 + spectral_cie_step_nm;
        const double lo = std::max(double(a[0]), x0), hi = std::min(double(b[0]), x1);
        if (hi > lo) {
            const auto curve_at = [&](double x) {
                return std::lerp(double(a[1]), double(b[1]), (x - a[0]) / (double(b[0]) - a[0]));
            };
            const auto y_at = [&](double x) {
                return std::lerp(cie[j - 1][1], cie[j][1], (x - x0) / spectral_cie_step_nm);
            };
            const double a0 = curve_at(lo), a1 = curve_at(hi), b0 = y_at(lo), b1 = y_at(hi);
            integral += (hi - lo) * ((2. * a0 + a1) * b0 + (a0 + 2. * a1) * b1) / 6.;
        }
        if (b[0] <= x1) ++i;
        if (x1 <= b[0]) ++j;
    }
    return integral / spectral_cie_y_integral;
}

[[nodiscard]] inline SpectralCurveRef append_spectral_curve(std::vector<runes::float2> &knots,
                                                            const SpectralCurve &curve) {
    validate_spectral_curve(curve);
    const auto maximum = std::numeric_limits<std::uint32_t>::max();
    if (knots.size() > maximum - curve.knots.size())
        throw std::invalid_argument("spectral curve table exceeds uint32 addressing");
    const SpectralCurveRef ref{static_cast<std::uint32_t>(knots.size()),
                               static_cast<std::uint32_t>(curve.knots.size())};
    knots.insert(knots.end(), curve.knots.begin(), curve.knots.end());
    return ref;
}

} // namespace sowilo
