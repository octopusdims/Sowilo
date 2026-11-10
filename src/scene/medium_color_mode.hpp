#pragma once

#include "medium/spectral_validation.hpp"
#include "scene/render_settings.hpp"

namespace sowilo {

inline void validate_medium_color_mode(const Medium &medium, ColorMode mode) {
    auto require_spectral = [](const char *kind, const std::string &name, const char *role) {
        throw std::invalid_argument(std::string(kind) + " '" + name + "'/" + role + " requires spectral color mode");
    };
    if (mode == ColorMode::Rgb) {
        if (const auto role = native_medium_role(medium)) require_spectral("medium", medium.name, role);
        if (medium.material)
            if (const auto role = native_volume_material_role(*medium.material))
                require_spectral("volume material", medium.material->name, role);
        return;
    }
    if (mode != ColorMode::Spectral) throw std::invalid_argument("invalid color mode");
    const std::string prefix = "spectral color mode does not support ";
    const auto suffix = " in medium '" + medium.name + "'";
    if (medium.kind == MediumKind::Vacuum && !medium_has_spectra(medium)) return;
    if (medium.kind == MediumKind::Grid && !medium.grid)
        throw std::invalid_argument("missing density grid" + suffix);
    if (medium.kind == MediumKind::Homogeneous && medium.grid)
        throw std::invalid_argument(prefix + "a density grid on a homogeneous medium" + suffix);
    if (medium.kind != MediumKind::Homogeneous && medium.kind != MediumKind::Grid)
        throw std::invalid_argument(prefix + "spectral coefficients on a vacuum medium" + suffix);
    if (medium.emission_grid) throw std::invalid_argument(prefix + "emission_grid" + suffix);
    if (medium.temperature_grid) throw std::invalid_argument(prefix + "temperature_grid" + suffix);
    if (medium.material) {
        const auto &material = *medium.material;
        auto require_constant = [&](const VolumeFieldRef &field, const char *role) {
            if (!field || !field->constant()) throw std::invalid_argument(prefix + "spatial volume " + role + suffix);
        };
        if (material.extinction_field) require_constant(material.extinction_field, "extinction");
        require_constant(material.albedo, "albedo");
        if (!material.phase) require_constant(material.anisotropy, "anisotropy");
        else if (material.phase->kind != PhaseKind::Rayleigh) {
            require_constant(material.phase->g1, "phase g1");
            if (material.phase->kind == PhaseKind::DualHg) {
                require_constant(material.phase->g2, "phase g2");
                require_constant(material.phase->weight, "phase weight");
            }
        }
    }
    validate_medium_spectra(medium);
}

} // namespace sowilo
