#pragma once
#include "integrator/path_resources.hpp"
#include "scene/scene.hpp"

namespace sowilo {
struct RenderResources : PathResources {};

[[nodiscard]] RenderResources prepare_render_resources(const runes::Device &, const HostScene &, const RenderSettings &,
                                                       const PreparationObserver & = {}, StartupMetrics * = nullptr);

} // namespace sowilo
