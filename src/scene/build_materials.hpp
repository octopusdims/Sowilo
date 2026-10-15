#pragma once
#include "surface/gpu_materials.hpp"

namespace sowilo {
struct HostScene;
class StartupMetrics;
[[nodiscard]] GpuMaterials upload_scene_materials(const runes::Device &, const HostScene &,
                                                 StartupMetrics * = nullptr);
} // namespace sowilo
