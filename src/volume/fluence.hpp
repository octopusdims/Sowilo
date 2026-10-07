#pragma once
#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include "light/light_set.hpp"
#include <array>
#include <vector>

namespace sowilo {
// Coarse unoccluded fluence used only to propose distances. Area lights are
// grouped into eight spatial clusters; environment fluence is constant. The
// transport estimator still evaluates visibility, radiance and phase exactly.
struct VolumeFluence {
    struct Cluster {
        Vec3 center;
        float radius_squared, power;
    };
    Vec3 center{};
    float inverse_extent = 1.f, environment = 1.f;
    std::vector<Cluster> clusters;
    gpu::Float at(gpu::V3 position) const {
        using namespace gpu;
        const auto p = scale(position - Float3{to_runes(center)}, inverse_extent);
        Var<float> result = environment;
        for (const auto &cluster : clusters) {
            const auto delta = p - Float3{to_runes(cluster.center)};
            result.store(result.load() + (cluster.power / maximum(dot3(delta, delta), cluster.radius_squared)));
        }
        return result.load();
    }
};
inline VolumeFluence prepare_volume_fluence(const HostLightSet &lights) {
    VolumeFluence result;
    double total = 0, environment = 0;
    for (const auto &light : lights.lights) total += light.power;
    if (total == 0) return result; // No external illumination: constant proposal.
    result.center = (lights.scene_lower + lights.scene_upper) * .5f;
    const auto extent = lights.scene_upper - lights.scene_lower;
    result.inverse_extent = 1.f / std::max({extent.x, extent.y, extent.z});
    struct Group {
        double power{};
        Vec3 lower{}, upper{};
        bool used{};
    };
    std::array<Group, 8> groups;
    for (const auto &light : lights.lights) {
        if (light.kind == LightKind::Environment ||
            (light.kind == LightKind::Analytic &&
             lights.analytic_position[light.index][3] == float(AnalyticLightKind::Directional))) {
            environment += light.power;
            continue;
        }
        if (light.power == 0) continue;
        const auto p = (light.lower + light.upper) * .5f;
        auto &group = groups[(p.x >= result.center.x ? 4 : 0) + (p.y >= result.center.y ? 2 : 0) +
                             (p.z >= result.center.z ? 1 : 0)];
        if (!group.used) {
            group.lower = light.lower;
            group.upper = light.upper;
            group.used = true;
        } else {
            group.lower = {std::min(group.lower.x, light.lower.x), std::min(group.lower.y, light.lower.y),
                           std::min(group.lower.z, light.lower.z)};
            group.upper = {std::max(group.upper.x, light.upper.x), std::max(group.upper.y, light.upper.y),
                           std::max(group.upper.z, light.upper.z)};
        }
        group.power += light.power;
    }
    result.environment = float(environment / total);
    for (const auto &group : groups)
        if (group.used) {
            const auto radius = (group.upper - group.lower) * (.5f * result.inverse_extent);
            result.clusters.push_back({((group.lower + group.upper) * .5f - result.center) * result.inverse_extent,
                                       std::max(dot(radius, radius), 1e-8f), float(group.power / total)});
        }
    return result;
}
} // namespace sowilo
