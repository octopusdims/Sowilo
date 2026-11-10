#pragma once
#include "scene/scene.hpp"
#include "surface/material_graph.hpp"
#include <stdexcept>
#include <string>

namespace sowilo {
// Validate after resolving the CLI or programmatic override. Parsing alone
// cannot decide whether native spectral parameters have an active consumer.
inline void validate_scene_color_mode(const HostScene &scene, ColorMode mode) {
    if (mode == ColorMode::Rgb) {
        auto require_spectral = [](const char *kind, const std::string &name, const char *field) {
            throw std::invalid_argument(std::string(kind) + " '" + name + "'/" + field +
                                        " requires spectral color mode");
        };
        for (const auto &material : scene.materials) {
            if (material.abbe_number) require_spectral("material", material.name, "abbe_number");
            if (material.color_spectrum)
                require_spectral("material", material.name, material.conductor_reflectance ? "reflectance" : "color");
            if (material.transmittance_spectrum) require_spectral("material", material.name, "transmittance");
            if (material.eta_spectrum) require_spectral("material", material.name, "eta");
            if (material.k_spectrum) require_spectral("material", material.name, "k");
        }
        for (const auto &emitter : scene.emitters)
            if (emitter.radiance_spectrum) require_spectral("area emitter", emitter.name, "radiance");
        for (const auto &light : scene.lights)
            if (light.intensity_spectrum)
                require_spectral("light", light.name,
                                 light.kind == AnalyticLightKind::Directional ? "irradiance" : "intensity");
        return;
    }
    if (mode != ColorMode::Spectral) throw std::invalid_argument("invalid color mode");

    auto require_nonparticipating = [&](std::uint32_t index) {
        if (index >= scene.media.size()) throw std::invalid_argument("medium index out of range");
        const auto &medium = scene.media[index];
        if (medium.kind == MediumKind::Vacuum) return;
        if (medium.kind == MediumKind::Homogeneous) {
            const bool zero_extinction = medium.material ? is_zero(material_extinction_lower(*medium.material)) &&
                                                               is_zero(material_extinction_upper(*medium.material))
                                                         : is_zero(medium.sigma_a) && is_zero(medium.sigma_s);
            // Thermal emission needs absorption. A zero-extinction, zero-source
            // medium may still provide a scalar index of refraction.
            if (zero_extinction && is_zero(medium.emission)) return;
        }
        throw std::invalid_argument("spectral color mode does not support participating medium '" + medium.name + "'");
    };
    for (const auto &volume : scene.volumes) require_nonparticipating(volume.medium_index);
    if (scene.camera.medium_index) require_nonparticipating(*scene.camera.medium_index);
    for (const auto &instance : scene.instances) {
        if (!instance.medium_interface) continue;
        if (instance.material_index < scene.materials.size())
            validate_dispersive_boundary(scene.materials[instance.material_index]);
        const auto boundary = *instance.medium_interface;
        if (boundary.interior != ~0u) require_nonparticipating(boundary.interior);
        if (boundary.exterior != ~0u) require_nonparticipating(boundary.exterior);
    }
}
} // namespace sowilo
