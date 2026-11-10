#pragma once

#include "medium/medium.hpp"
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
