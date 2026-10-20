#pragma once
#include "surface/material_resources.hpp"

namespace sowilo {
struct HostScene;
class StartupMetrics;
[[nodiscard]] MaterialResources upload_scene_materials(const runes::Device &, const HostScene &,
                                                       StartupMetrics * = nullptr);
} // namespace sowilo
