#pragma once
#include "light/light_set.hpp"
#include "geometry/bounds.hpp"
#include "surface/area_emitter.hpp"
#include <span>

namespace sowilo {
// Scene resolves references/placements; this builder owns light records, IDs,
// world-area calculations and power estimates, without a complete HostScene.
class LightSetPreparation {
    HostLightSet result_;
    bool has_bounds_{};
public:
    LightSetPreparation();
    [[nodiscard]] std::uint32_t add_instance(const Mesh &, const Bounds &local_bounds, const Mat4 &,
                                           Vec3 velocity, float shutter_open, float shutter_close);
    void add_area_emitter(std::uint32_t instance, const Mesh &, const Mat4 &, Vec3 velocity,
                          float shutter_open, float shutter_close, const AreaEmitter &);
    void include_volume_corner(Vec3);
    [[nodiscard]] HostLightSet finish(std::span<const AnalyticLight>, const EnvironmentDistribution &) &&;
};
} // namespace sowilo
