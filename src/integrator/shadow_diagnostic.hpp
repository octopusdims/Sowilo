#pragma once
#include "geometry/ray_query.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"

namespace sowilo::dsl {
inline Float3 shadow_diagnostic_color(runes::Value<bool> normal_mismatch, runes::Value<bool> blocked,
                                      runes::Value<bool> same_instance, runes::Value<bool> near_origin,
                                      runes::Value<bool> backface, runes::Value<bool> boundary) {
    Var<runes::float3> color = runes::float3{.03f, .03f, .03f};
    if_(blocked, [&] {
        color.store(runes::float3{0, 1, 0});
        if_(same_instance, [&] {
            color.store(runes::float3{0, 1, 1});
            if_(backface, [&] {
                color.store(runes::float3{0, 0, 1});
                if_(boundary, [&] { color.store(runes::float3{1, 0, 1}); });
            });
            if_(near_origin, [&] { color.store(runes::float3{1, 1, 0}); });
        });
    });
    if_(normal_mismatch, [&] { color.store(runes::float3{1, 0, 0}); });
    return color.load();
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
    if_(debug.bounce.load() == 0u, [&] {
        const auto hit = trace_scene(scene, ray, shutter);
        Var<bool> same = false, near = false, backface = false, boundary = false;
        if_(hit.hit, [&] {
            same.store(hit.instance_index == debug.instance.load());
            const auto blocker = surface_interaction(scene, hit, ray, Float{0.f}, false, shutter);
            backface.store(dot3(blocker.ng, -ray.direction) <= 0.f);
            // Compare world distances; area shadow rays have non-unit directions.
            const auto offset = ray.origin - surface.position;
            near.store(hit.t * sqrt(dot3(ray.direction, ray.direction)) < 16.f * sqrt(dot3(offset, offset)));
            if (scene.triangle_count)
                if_(!hit_native_curve(scene, hit), [&] {
                    const auto mask = debug.boundaries->read(triangle_index(scene, hit));
                    const auto u = extract<0>(hit.barycentrics), v = extract<1>(hit.barycentrics);
                    boundary.store((((mask & 1u) != 0u) & (v <= .02f)) |
                                   (((mask & 2u) != 0u) & (1.f - u - v <= .02f)) |
                                   (((mask & 4u) != 0u) & (u <= .02f)));
                });
        });
        debug.color.store(
            shadow_diagnostic_color((dot3(surface.ns, ray.direction) > 0.f) & (dot3(surface.ng, ray.direction) <= 0.f),
                                    hit.hit, same.load(), near.load(), backface.load(), boundary.load()));
    });
}
} // namespace sowilo::dsl
