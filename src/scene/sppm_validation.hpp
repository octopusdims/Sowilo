#pragma once
#include "scene/scene.hpp"
#include <cmath>
#include <stdexcept>

namespace sowilo {
// Called after CLI overrides, before creating a rendering device.
inline void validate_sppm_scene(const HostScene &scene, const RenderSettings &settings) {
    if (settings.mnee || settings.mnee_statistics) throw std::invalid_argument("SPPM cannot use MNEE");
    if (settings.color_mode != ColorMode::Rgb) throw std::invalid_argument("SPPM requires RGB color mode");
    if (settings.aovs) throw std::invalid_argument("SPPM does not support AOVs");
    if (settings.volume_statistics) throw std::invalid_argument("SPPM does not support volume statistics");
    if (std::isfinite(scene.film.max_component))
        throw std::invalid_argument("SPPM does not support per-sample film.max_component clipping");
    if (!is_zero(scene.camera.velocity)) throw std::invalid_argument("SPPM requires a static camera");
    if (scene.environment || scene.camera_environment)
        throw std::invalid_argument("SPPM does not support environment lighting or camera environments");
    for (const auto &medium : scene.media)
        if (medium.kind != MediumKind::Vacuum)
            throw std::invalid_argument("SPPM requires vacuum, found medium '" + medium.name + "'");
    for (const auto &light : scene.lights) {
        if (light.kind != AnalyticLightKind::Point)
            throw std::invalid_argument("SPPM supports only point and area lights, found light '" + light.name + "'");
        if (light.light_link_mask) throw std::invalid_argument("SPPM does not support light links");
    }
    for (const auto &emitter : scene.emitters)
        if (emitter.light_link_mask) throw std::invalid_argument("SPPM does not support light links");
    for (const auto &instance : scene.instances) {
        if (!is_zero(instance.velocity))
            throw std::invalid_argument("SPPM requires static geometry, found moving instance '" + instance.name + "'");
        if (instance.alpha_texture) throw std::invalid_argument("SPPM does not support alpha cutouts");
        if (instance.light_link_mask) throw std::invalid_argument("SPPM does not support light links");
        if (instance.medium_interface)
            throw std::invalid_argument("SPPM requires standalone surfaces without medium interfaces");
    }
    for (const auto &material : scene.materials) {
        if (material.alpha_texture) throw std::invalid_argument("SPPM does not support alpha cutouts");
        switch (material.kind) {
        case MaterialKind::Matte:
        case MaterialKind::Plastic:
        case MaterialKind::Conductor:
        case MaterialKind::Dielectric:
        case MaterialKind::ThinDielectric:
            break;
        default:
            throw std::invalid_argument("SPPM does not support material '" + material.name + "'");
        }
    }
}
} // namespace sowilo
