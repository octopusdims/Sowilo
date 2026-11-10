#pragma once

#include <cmath>

namespace sowilo::test {
inline double peak_planck(double nm, double kelvin) {
    if (kelvin <= 100.) return 0.;
    constexpr double h = 6.62607015e-34, c = 299792458., k = 1.380649e-23;
    constexpr double wien = 2.897771955e-3;
    const double wavelength = nm * 1e-9, peak = wien / kelvin;
    return std::pow(peak / wavelength, 5) * std::expm1(h * c / (k * wien)) /
           std::expm1(h * c / (k * wavelength * kelvin));
}

} // namespace sowilo::test
