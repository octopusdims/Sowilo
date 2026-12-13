#pragma once
#include "core/shader.hpp"
#include "geometry/ray_query.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"

namespace sowilo::dsl {
inline Float3 shadow_diagnostic_color(runes::Value<bool> normal_mismatch, runes::Value<bool> blocked,
                                      runes::Value<bool> same_instance, runes::Value<bool> near_origin,
                                      runes::Value<bool> backface, runes::Value<bool> boundary) {
    Var color = runes::float3{.03f, .03f, .03f};
    $if (blocked) {
        color = runes::float3{0, 1, 0};
        $if (same_instance) {
            color = runes::float3{0, 1, 1};
            $if (backface) {
                color = runes::float3{0, 0, 1};
                $if (boundary) {
                    color = runes::float3{1, 0, 1};
                };
            };
            $if (near_origin) {
                color = runes::float3{1, 1, 0};
            };
        };
    };
    $if (normal_mismatch) {
        color = runes::float3{1, 0, 0};
    };
    return color;
}
struct ShadowDiagnostic {
    bool enabled{};
    Var<std::uint32_t> bounce{0u}, instance{0u};
    Var<runes::float3> color = runes::float3{};
    runes::Buffer<std::uint32_t> boundaries;
};
inline void record_shadow(const GeometryResources &scene, const Surface &surface, const Ray &ray,
                          ShadowDiagnostic &debug, const runes::Float *shutter = nullptr) {
    if (!debug.enabled) return;
    $if (debug.bounce == 0u) {
        const auto hit = trace_scene(scene, ray, shutter);
        Var same = false, near = false, backface = false, boundary = false;
        $if (hit.hit) {
            same = hit.instance_index == debug.instance;
            const auto blocker = surface_interaction(scene, hit, ray, Float{0.f}, false, shutter);
            backface = dot3(blocker.ng, -ray.direction) <= 0.f;
            // Compare world distances; area shadow rays have non-unit directions.
            const auto offset = ray.origin - surface.position;
            near = hit.t * sqrt(dot3(ray.direction, ray.direction)) < 16.f * sqrt(dot3(offset, offset));
            if (scene.triangle_count)
                $if (!hit_native_curve(scene, hit)) {
                    const auto mask = debug.boundaries->read(triangle_index(scene, hit));
                    const auto u = hit.barycentrics.x, v = hit.barycentrics.y;
                    boundary = any(all((mask & 1u) != 0u, v <= .02f), all((mask & 2u) != 0u, 1.f - u - v <= .02f),
                                   all((mask & 4u) != 0u, u <= .02f));
                };
        };
        debug.color =
            shadow_diagnostic_color(all(dot3(surface.ns, ray.direction) > 0.f, dot3(surface.ng, ray.direction) <= 0.f),
                                    hit.hit, same, near, backface, boundary);
    };
}
} // namespace sowilo::dsl
