#pragma once
#include "integrator/path_resources.hpp"

namespace sowilo {
struct HostScene;
struct RenderResources : PathResources {
    PreparedLightSampler emission_sampler;
    Vec3 scene_lower{}, scene_upper{};
};

[[nodiscard]] RenderResources prepare_render_resources(const runes::Device &, const HostScene &, const RenderSettings &,
                                                       const PreparationObserver & = {}, StartupMetrics * = nullptr);

} // namespace sowilo
