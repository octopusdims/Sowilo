#pragma once

#include "medium/medium.hpp"
#include "medium/blackbody.hpp"
#include "medium/density_grid.hpp"
#include <limits>
#include <stdexcept>

namespace sowilo {

inline const char *native_volume_material_role(const MediumMaterial &material) {
    if (material.extinction_spectrum) return "extinction";
    if (material.albedo_spectrum) return "albedo";
    return nullptr;
}

inline const char *native_medium_role(const Medium &medium) {
    if (medium.sigma_a_spectrum) return "sigma_a";
    if (medium.sigma_s_spectrum) return "sigma_s";
    if (medium.emission_spectrum) return "emission";
    return nullptr;
}

inline bool medium_has_spectra(const Medium &medium) {
    return native_medium_role(medium) || (medium.material && native_volume_material_role(*medium.material));
}

inline bool medium_has_native_extinction(const Medium &medium) {
    return medium.sigma_a_spectrum || medium.sigma_s_spectrum ||
           (medium.material && medium.material->extinction_spectrum);
}

inline float maximum_medium_band(const std::optional<SpectralCurve> &curve, Vec3 rgb) {
    return curve ? spectral_curve_maximum(*curve) : std::max({rgb[0], rgb[1], rgb[2]});
}

inline double native_extinction_envelope(const Medium &medium) {
    if (medium.material)
        return maximum_medium_band(medium.material->extinction_spectrum, material_extinction_upper(*medium.material));
    return double(maximum_medium_band(medium.sigma_a_spectrum, medium.sigma_a)) +
           maximum_medium_band(medium.sigma_s_spectrum, medium.sigma_s);
}

inline bool medium_has_ordinary_emission(const Medium &medium) {
    return maximum_medium_band(medium.emission_spectrum, medium.emission) > 0.f;
}

inline double spectral_absorption_upper(const Medium &medium) {
    if (!medium.material) return maximum_medium_band(medium.sigma_a_spectrum, medium.sigma_a);
    const auto &material = *medium.material;
    float minimum_albedo = 0.f;
    if (material.albedo_spectrum) {
        const auto &knots = material.albedo_spectrum->knots;
        if (!knots.empty() && knots.front()[0] == spectral_lambda_min_nm && knots.back()[0] == spectral_lambda_max_nm) {
            minimum_albedo = 1.f;
            for (const auto &knot : knots) minimum_albedo = std::min(minimum_albedo, knot[1]);
        }
    } else if (material.albedo) {
        const auto lower = material.albedo->lower;
        minimum_albedo = std::min({lower[0], lower[1], lower[2]});
    }
    // A positive extinction band and an absorbing albedo band can intersect
    // between RGB anchors even when every channel-wise product is zero.
    return native_extinction_envelope(medium) * (1. - minimum_albedo);
}

[[noreturn]] inline void invalid_spectral_temperature(const Medium &medium, const char *message) {
    throw std::invalid_argument("spectral medium '" + medium.name + "'/temperature_grid " + message);
}

struct SpectralTemperatureRange {
    double lower{}, upper{};
};

inline SpectralTemperatureRange spectral_temperature_range(const Medium &medium) {
    if (!medium.temperature_grid) return {};
    if (!std::isfinite(medium.temperature_offset) || !std::isfinite(medium.temperature_scale) ||
        medium.temperature_scale < 0.f || !std::isfinite(medium.emission_scale) || medium.emission_scale < 0.f)
        invalid_spectral_temperature(medium, "requires finite temperature controls and nonnegative scales");
    constexpr double fp32_limit = std::numeric_limits<float>::max();
    // The zero background participates in the transform even outside the
    // active temperature grid. Match the shader's subtraction before scaling.
    const auto &asset = *medium.temperature_grid;
    const double raw_lo = double(std::min(0.f, asset.range_min)) - medium.temperature_offset;
    const double raw_hi = double(std::max(0.f, asset.range_max)) - medium.temperature_offset;
    if (!(std::abs(raw_lo) <= fp32_limit && std::abs(raw_hi) <= fp32_limit))
        invalid_spectral_temperature(medium, "temperature subtraction exceeds FP32 range");
    const double scaled_lo = double(float(raw_lo)) * medium.temperature_scale;
    const double scaled_hi = double(float(raw_hi)) * medium.temperature_scale;
    if (!(std::abs(scaled_lo) <= fp32_limit && std::abs(scaled_hi) <= fp32_limit))
        invalid_spectral_temperature(medium, "temperature scaling exceeds FP32 range");
    const double authored_upper = raw_hi * medium.temperature_scale;
    if (authored_upper > maximum_blackbody_temperature)
        invalid_spectral_temperature(medium, "temperature exceeds supported 50000 kelvin");
    const double lower = std::min(raw_lo * medium.temperature_scale, double(float(scaled_lo)));
    double upper = std::max(authored_upper, double(float(scaled_hi)));
    if (upper > minimum_blackbody_temperature)
        upper = std::min(maximum_blackbody_temperature,
                         double(std::nextafter(float(upper), std::numeric_limits<float>::infinity())));
    return {lower, upper};
}

inline void validate_spectral_temperature(const Medium &medium) {
    const auto [temperature_lower, upper] = spectral_temperature_range(medium);
    if (upper <= minimum_blackbody_temperature || medium.emission_scale == 0.f) return;
    const double lower = std::max(minimum_blackbody_temperature, temperature_lower);
    const double exponent = std::clamp(blackbody_peak_exponent,
                                       blackbody_radiation_nm_k / (spectral_lambda_max_nm * upper),
                                       blackbody_radiation_nm_k / (spectral_lambda_min_nm * lower));
    const double density = medium.kind == MediumKind::Grid && medium.grid
                               ? double(medium.grid->maximum()) * medium.density_scale
                               : 1.;
    const double bound = spectral_absorption_upper(medium) * density * peak_normalized_planck(exponent) *
                         spectral_cie_y_integral * medium.emission_scale;
    // Log-domain device evaluation adds several rounded terms before exp2.
    // Leave room below the exponent at which that operation overflows FP32.
    constexpr double rounding_margin = 4096. * std::numeric_limits<float>::epsilon();
    if (!(bound <= std::numeric_limits<float>::max() / (1. + rounding_margin)))
        invalid_spectral_temperature(medium, "thermal emission bound exceeds FP32 range");
}

inline void validate_volume_material_spectra(const MediumMaterial &material) {
    if (material.extinction_spectrum) {
        validate_spectral_curve(*material.extinction_spectrum);
        if (material.extinction_field || !is_zero(material.extinction))
            throw std::invalid_argument("volume material spectral extinction conflicts with RGB extinction");
    }
    if (material.albedo_spectrum) {
        validate_spectral_curve(*material.albedo_spectrum);
        if (spectral_curve_maximum(*material.albedo_spectrum) > 1.f)
            throw std::invalid_argument("volume material spectral albedo must stay in [0,1]");
        if (material.albedo && !material.albedo->constant())
            throw std::invalid_argument("volume material spectral albedo conflicts with a spatial RGB albedo");
    }
}

inline void validate_medium_spectra(const Medium &medium) {
    auto validate_curve = [](const std::optional<SpectralCurve> &curve, Vec3 rgb) {
        if (!curve) return;
        validate_spectral_curve(*curve);
        if (!is_zero(rgb)) throw std::invalid_argument("medium spectral coefficient conflicts with its RGB value");
    };
    validate_curve(medium.sigma_a_spectrum, medium.sigma_a);
    validate_curve(medium.sigma_s_spectrum, medium.sigma_s);
    validate_curve(medium.emission_spectrum, medium.emission);
    if (medium.material) {
        validate_volume_material_spectra(*medium.material);
        if (medium.sigma_a_spectrum || medium.sigma_s_spectrum)
            throw std::invalid_argument("volume material conflicts with native sigma_a or sigma_s");
    }
    if (medium_has_native_extinction(medium) && native_extinction_envelope(medium) >= std::numeric_limits<float>::max())
        throw std::invalid_argument("volume spectral extinction exceeds FP32 range");
}

} // namespace sowilo
