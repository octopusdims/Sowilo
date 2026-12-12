#pragma once
#include "geometry/resources.hpp"

namespace sowilo {
struct HostScene;
class StartupMetrics;
// Builds static native structures and uploads shading data using only Runes.
// Throws a descriptive exception on unsupported RT, malformed input or device failure.
[[nodiscard]] GeometryResources upload_scene(const runes::Device &, const HostScene &, StartupMetrics * = nullptr);
// Call after preparing material, lighting and boundary resources. Releases host
// geometry as soon as its renderer-owned resources have been built.
[[nodiscard]] GeometryResources upload_scene_consuming_geometry(const runes::Device &, HostScene &,
                                                                StartupMetrics * = nullptr);
// Upload the same shading representation without building native acceleration
// structures, for compute-only consumers and interpreter validation.
[[nodiscard]] GeometryResources upload_geometry(const runes::Device &, const HostScene &, StartupMetrics * = nullptr);

} // namespace sowilo
