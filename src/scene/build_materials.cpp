#include "scene/build_materials.hpp"
#include "scene/scene.hpp"
#include "surface/prepare_materials.hpp"

namespace sowilo {
MaterialResources upload_scene_materials(const runes::Device &device, const HostScene &scene, StartupMetrics *metrics) {
    StartupTimer total{metrics, "materials_prepare"};
    if (scene.materials.empty() && scene.instances.empty() && !scene.volumes.empty()) return {};
    MaterialPreparation preparation{scene.materials, {scene.textures, scene.images, scene.checkers}, metrics};
    for (const auto &instance : scene.instances) {
        const auto where = "instance '" + instance.name + "'";
        if (instance.material_index >= scene.materials.size())
            throw std::invalid_argument("materials: " + where + ": material index is out of range");
        const auto &fallback = scene.materials[instance.material_index].alpha_texture;
        preparation.add_alpha_program(instance.alpha_texture ? instance.alpha_texture : fallback, where);
    }
    return std::move(preparation).upload(device);
}
} // namespace sowilo
