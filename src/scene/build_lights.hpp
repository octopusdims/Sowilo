#pragma once
#include "light/light_set.hpp"

namespace sowilo {
struct HostScene;
[[nodiscard]] HostLightSet make_scene_light_set(const HostScene &, const EnvironmentDistribution &);
} // namespace sowilo
