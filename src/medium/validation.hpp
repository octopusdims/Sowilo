#pragma once
#include "medium/cell_table.hpp"
#include "medium/blackbody.hpp"
#include "medium/phase_descriptor.hpp"

namespace sowilo {
inline bool finite_nonnegative(float value) { return std::isfinite(value) && value >= 0.f; }
inline bool medium_coefficients_valid(const Medium &m) {
    return nonnegative(m.sigma_a) && nonnegative(m.sigma_s) && nonnegative(m.emission) && finite_extinction(m) &&
           valid_phase_asymmetry(m.g) && finite_nonnegative(m.density_scale) &&
           finite_nonnegative(m.temperature_scale) && std::isfinite(m.temperature_offset) &&
           finite_nonnegative(m.emission_scale);
}
inline bool material_ranges_valid(const MediumMaterial &v) {
    return nonnegative(material_extinction_lower(v)) && nonnegative(material_extinction_upper(v)) &&
           (!v.extinction_field || v.extinction_field->type == VolumeFieldType::Color) &&
           v.albedo->type == VolumeFieldType::Color && nonnegative(v.albedo->lower) && v.albedo->upper[0] <= 1.f &&
           v.albedo->upper[1] <= 1.f && v.albedo->upper[2] <= 1.f && v.anisotropy->type == VolumeFieldType::Scalar &&
           valid_phase_asymmetry(v.anisotropy->lower[0]) && valid_phase_asymmetry(v.anisotropy->upper[0]);
}
inline void validate_medium(const Medium &m) {
    if (!medium_coefficients_valid(m))
        throw std::invalid_argument("volume arena medium has invalid coefficients or scales");
    if (m.kind == MediumKind::Grid && !m.grid)
        throw std::invalid_argument("volume arena grid medium has no density asset");
    if (m.grid && double(m.grid->maximum()) * m.density_scale >
                      double(std::numeric_limits<float>::max()) / (1. + coefficient_ulp_margin))
        throw std::invalid_argument("scaled volume density exceeds FP32 headroom");
    if (m.temperature_grid)
        validate_temperature_range(m.temperature_grid->range_max, m.temperature_offset, m.temperature_scale);
    if (!m.material) return;
    const auto &v = *m.material;
    validate_volume_field(v.albedo);
    validate_volume_field(v.anisotropy);
    if (v.extinction_field) validate_volume_field(v.extinction_field);
    if (!material_ranges_valid(v)) throw std::invalid_argument("volume arena material has invalid parameter ranges");
    if (v.phase) validate_phase_descriptor(*v.phase);
}

} // namespace sowilo
