#pragma once
#include "geometry/gpu_geometry.hpp"

namespace sowilo {
struct HostScene;
class StartupMetrics;
// Builds static native structures and uploads shading data using only Runes.
// Throws a descriptive exception on unsupported RT, malformed input or GPU failure.
[[nodiscard]] GpuScene upload_scene(const runes::Device &, const HostScene &, StartupMetrics * = nullptr);
// Upload the same shading representation without building native acceleration
// structures, for compute-only consumers and interpreter validation.
[[nodiscard]] GpuScene upload_geometry(const runes::Device &, const HostScene &, StartupMetrics * = nullptr);

} // namespace sowilo
