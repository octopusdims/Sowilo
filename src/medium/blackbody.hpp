#pragma once
#include "core/math.hpp"
#include "core/spectrum.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sowilo {
inline constexpr double maximum_blackbody_temperature = 50000.;
inline constexpr double minimum_blackbody_temperature = 100.;
inline constexpr double blackbody_radiation_nm_k = 1e9 * (6.62606957e-34 * 299792458. / 1.3806488e-23);
inline constexpr double blackbody_peak_exponent = blackbody_radiation_nm_k / 2.8977721e6;

inline double peak_normalized_planck(double exponent) {
    return std::pow(exponent / blackbody_peak_exponent, 5) * std::expm1(blackbody_peak_exponent) *
           std::exp(-exponent) / -std::expm1(-exponent);
}

namespace volume_table {
// The transport LUT includes both temperature endpoints.
inline constexpr unsigned blackbody_lut_resolution = 8192;
inline constexpr float blackbody_lut_last = static_cast<float>(blackbody_lut_resolution);
inline constexpr float blackbody_lut_scale = blackbody_lut_last / static_cast<float>(maximum_blackbody_temperature);
}

inline void validate_temperature_range(double field_maximum, float offset, float scale) {
    if ((field_maximum - offset) * scale > maximum_blackbody_temperature)
        throw std::invalid_argument("temperature exceeds supported 50000 kelvin");
}

// Integrate a peak-normalized Planck spectrum with the CIE standard observer
// using 5 nm trapezoidal quadrature, then convert XYZ to linear sRGB.
// Peak normalization and the nanometre integration measure preserve the emission
// scale of imported PBRT scenes; this is not an absolute SI blackbody radiance.
// Do not divide an emission integral by the CIE Y reflectance normalization.
// Out-of-gamut negatives are clipped for nonnegative RGB transport.
inline Vec3 blackbody_rgb(double kelvin) {
    if (!(kelvin > minimum_blackbody_temperature) || !std::isfinite(kelvin)) return {};
    constexpr double c2 = 6.62606957e-34 * 299792458. / 1.3806488e-23;
    const double peak = 2.8977721e-3 / kelvin;
    const double peak_exponent = c2 / (peak * kelvin);
    std::array<double, 3> xyz{};
    for (unsigned i = 0; i < cie.size(); ++i) {
        const double wavelength = (360. + 5. * i) * 1e-9;
        const double exponent = c2 / (wavelength * kelvin);
        const double radiance =
            exponent > 700. ? 0. : std::pow(peak / wavelength, 5) * std::expm1(peak_exponent) / std::expm1(exponent);
        const double weight = (i == 0 || i + 1 == cie.size()) ? 2.5 : 5.;
        for (unsigned c = 0; c < 3; ++c) xyz[c] += weight * radiance * cie[i][c];
    }
    return {float(std::max(0., 3.2409699419 * xyz[0] - 1.53738317757 * xyz[1] - .498610760293 * xyz[2])),
            float(std::max(0., -.969243636281 * xyz[0] + 1.87596750151 * xyz[1] + .0415550574072 * xyz[2])),
            float(std::max(0., .055630079697 * xyz[0] - .203976958889 * xyz[1] + 1.05697151424 * xyz[2]))};
}
} // namespace sowilo
