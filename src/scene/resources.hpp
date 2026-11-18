#pragma once
#include "surface/material_resources.hpp"
#include "light/light_set.hpp"
#include "scene/render_settings.hpp"
#include "scene/volume_resources.hpp"

namespace sowilo {
struct HostScene;
class StartupMetrics;
// Immutable scene shading resources. Geometry/acceleration is owned by GeometryResources.
// Renderer-owned camera, film, filter and sample sequences are kept separately.
struct SceneResources {
    MaterialResources materials;
    LightResources lights;
    VolumeResources volumes;
    runes::Buffer<std::uint32_t> boundaries;
};
struct PreparedSceneResources {
    SceneResources resources;
    HostLightSet light_selection_input;
};
[[nodiscard]] PreparedSceneResources prepare_scene_resources(const runes::Device &, const HostScene &,
                                                             bool shadow_boundaries = false, StartupMetrics * = nullptr,
                                                             ColorMode = ColorMode::Rgb);
} // namespace sowilo
