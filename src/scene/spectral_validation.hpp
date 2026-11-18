#pragma once
#include "scene/medium_color_mode.hpp"
#include "scene/scene.hpp"
#include "surface/material_graph.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace sowilo {
inline void validate_rgb_scene_color_mode(const HostScene &scene) {
    auto require_spectral = [](const char *kind, const std::string &name, const char *field) {
        throw std::invalid_argument(std::string(kind) + " '" + name + "'/" + field + " requires spectral color mode");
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
    for (const auto &material : scene.volume_materials)
        if (material)
            if (const auto role = native_volume_material_role(*material))
                require_spectral("volume material", material->name, role);
    for (const auto &medium : scene.media) validate_medium_color_mode(medium, ColorMode::Rgb);
}

// The device-free diagnostic applies the color-mode rules that spectral
// resource preparation checks while assembling the relevant resources.
inline void validate_scene_color_mode(const HostScene &scene, ColorMode mode) {
    if (mode == ColorMode::Rgb) {
        validate_rgb_scene_color_mode(scene);
        return;
    }
    if (mode != ColorMode::Spectral) throw std::invalid_argument("invalid color mode");

    std::vector<bool> validated_media(scene.media.size());
    auto validate_referenced_medium = [&](std::uint32_t index) {
        if (index >= scene.media.size()) throw std::invalid_argument("medium index out of range");
        if (validated_media[index]) return;
        validate_medium_color_mode(scene.media[index], mode);
        validated_media[index] = true;
    };
    for (const auto &volume : scene.volumes) validate_referenced_medium(volume.medium_index);
    if (scene.camera.medium_index) validate_referenced_medium(*scene.camera.medium_index);
    for (const auto &instance : scene.instances) {
        if (!instance.medium_interface) continue;
        if (instance.material_index < scene.materials.size())
            validate_dispersive_boundary(scene.materials[instance.material_index]);
        const auto boundary = *instance.medium_interface;
        if (boundary.interior != ~0u) validate_referenced_medium(boundary.interior);
        if (boundary.exterior != ~0u) validate_referenced_medium(boundary.exterior);
    }
}
} // namespace sowilo
