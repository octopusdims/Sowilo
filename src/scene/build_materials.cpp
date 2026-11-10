#include "scene/build_materials.hpp"
#include "scene/scene.hpp"
#include "surface/material_graph.hpp"
#include "surface/prepare_materials.hpp"

namespace sowilo {
MaterialResources upload_scene_materials(const runes::Device &device, const HostScene &scene, StartupMetrics *metrics,
                                         bool spectral) {
    StartupTimer total{metrics, "materials_prepare"};
    if (scene.materials.empty() && scene.instances.empty() && !scene.volumes.empty()) return {};
    MaterialPreparation preparation{scene.materials, {scene.textures, scene.images, scene.checkers}, metrics, spectral};
    for (const auto &instance : scene.instances) {
        const auto where = "instance '" + instance.name + "'";
        if (instance.material_index >= scene.materials.size())
            throw std::invalid_argument("materials: " + where + ": material index is out of range");
        const auto &material = scene.materials[instance.material_index];
        if (instance.medium_interface) validate_dispersive_boundary(material);
        const auto &fallback = material.alpha_texture;
        preparation.add_alpha_program(instance.alpha_texture ? instance.alpha_texture : fallback, where);
    }
    return std::move(preparation).upload(device);
}
} // namespace sowilo
