#pragma once
#include "geometry/interaction.hpp"

namespace sowilo::gpu {
inline Float3 shadow_diagnostic_color(runes::Expr<bool> normal_mismatch, runes::Expr<bool> blocked,
                                      runes::Expr<bool> same_instance, runes::Expr<bool> near_origin,
                                      runes::Expr<bool> backface, runes::Expr<bool> boundary) {
    Float3 color = runes::float3{.03f, .03f, .03f};
    if_(blocked, [&] {
        color = runes::float3{0, 1, 0};
        if_(same_instance, [&] {
            color = runes::float3{0, 1, 1};
            if_(backface, [&] {
                color = runes::float3{0, 0, 1};
                if_(boundary, [&] { color = runes::float3{1, 0, 1}; });
            });
            if_(near_origin, [&] { color = runes::float3{1, 1, 0}; });
        });
    });
    if_(normal_mismatch, [&] { color = runes::float3{1, 0, 0}; });
    return color;
}
struct ShadowDiagnostic {
    bool enabled{};
    UInt bounce{0u}, instance{0u};
    Float3 color = runes::float3{};
    runes::Buffer<std::uint32_t> boundaries;
};
inline void record_shadow(const GpuScene &scene, const Surface &surface, const Ray &ray, ShadowDiagnostic &debug) {
    if (!debug.enabled) return;
    if_(debug.bounce == 0u, [&] {
        const auto hit = trace_scene(scene, ray);
        Bool same = false, near = false, backface = false, boundary = false;
        if_(hit.hit, [&] {
            same = hit.instance_index == debug.instance;
            const auto blocker = surface_interaction(scene, hit, -ray.direction, Float{0.f});
            backface = dot3(blocker.ng, -ray.direction) <= 0.f;
            // Compare world distances; area shadow rays have non-unit directions.
            const auto offset = ray.origin - surface.position;
            near = hit.t * sqrt(dot3(ray.direction, ray.direction)) < 16.f * sqrt(dot3(offset, offset));
            const auto mask = debug.boundaries->read(triangle_index(scene, hit));
            const auto u = extract<0>(hit.barycentrics), v = extract<1>(hit.barycentrics);
            boundary = (((mask & 1u) != 0u) & (v <= .02f)) | (((mask & 2u) != 0u) & (1.f - u - v <= .02f)) |
                       (((mask & 4u) != 0u) & (u <= .02f));
        });
        debug.color =
            shadow_diagnostic_color((dot3(surface.ns, ray.direction) > 0.f) & (dot3(surface.ng, ray.direction) <= 0.f),
                                    hit.hit, same, near, backface, boundary);
    });
}
} // namespace sowilo::gpu
