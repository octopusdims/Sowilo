#pragma once
#include "surface/gpu_materials.hpp"
#include "light/light_set.hpp"
#include "scene/gpu_volumes.hpp"
#include "medium/control_settings.hpp"

namespace sowilo {
struct HostScene;
class StartupMetrics;
// Immutable scene shading resources. Geometry/acceleration is owned by GeometryResources.
// Renderer-owned camera, film, filter and sample sequences are kept separately.
struct SceneResources {
    GpuMaterials materials;
    GpuLightSet lights;
    GpuVolumes volumes;
    runes::Buffer<std::uint32_t> boundaries;
};
struct PreparedSceneResources {
    SceneResources resources;
    HostLightSet light_selection_input;
};
[[nodiscard]] PreparedSceneResources prepare_scene_resources(const runes::Device &, const HostScene &,
    VolumeControlSettings = {}, bool shadow_boundaries = false, StartupMetrics * = nullptr);
} // namespace sowilo
