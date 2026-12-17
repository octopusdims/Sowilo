#pragma once
#include "scene/sppm_validation.hpp"
#include <algorithm>
#include <stdexcept>

namespace sowilo {
// Validate effective settings after applying CLI overrides. Both the
// diagnostic command and the renderer can do this before creating a device.
inline void validate_integrator(const HostScene &scene, const RenderSettings &settings) {
    if (settings.integrator == IntegratorKind::Sppm) {
        validate_sppm_scene(scene, settings);
        return;
    }
    if (!settings.mnee) return;
    if (settings.depth < 2 || !settings.mnee_trial_batch)
        throw std::invalid_argument("MNEE requires depth >= 2 and a positive trial batch");
    if (std::ranges::none_of(scene.instances, &Instance::mnee_caster))
        throw std::invalid_argument("MNEE needs at least one instance with mnee_caster=true");
    if (scene.lights.empty() && std::ranges::none_of(scene.instances, [](const Instance &i) {
            return i.emitter_index.has_value();
        }))
        throw std::invalid_argument("MNEE requires an area, point, spot or directional light");
}
} // namespace sowilo
