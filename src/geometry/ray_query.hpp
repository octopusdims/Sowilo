#pragma once
#include "core/dsl_math.hpp"
#include "geometry/resources.hpp"
#include "geometry/ray_state.hpp"

namespace sowilo::dsl {
inline Hit trace_scene(const GeometryResources &scene, const Ray &ray, const runes::Float *shutter = nullptr) {
    if (!scene.accel.valid()) return {Bool{false}, Float{ray.t_max}, UInt{~0u}, UInt{~0u}, Float2{runes::float2{}}};
    HitState result{scene.accel->trace_closest(ray)};
    for (const auto &moving : scene.moving) {
        Var<float> time = 0.f;
        if (shutter) time.store(*shutter);
        Var<float> limit = ray.t_max;
        if_(result.hit.load(), [&] { limit.store(result.t.load()); });
        const auto offset =
            scale(Float3{runes::float3{moving.velocity[0], moving.velocity[1], moving.velocity[2]}}, time.load());
        const auto hit = moving.accel->trace_closest(Ray{ray.origin - offset, ray.direction, ray.t_min, limit.load()});
        if_(hit.hit, [&] {
            result.store(hit);
            result.instance_index.store(moving.index);
        });
    }
    return result.load();
}
// Rejected intersections advance by one representable distance. Keep
// the same interval, shutter and global instance IDs for each retry.
template <typename Accept>
inline Hit trace_scene_if(const GeometryResources &scene, const Ray &ray, const runes::Float *shutter, Accept accept) {
    if (!scene.accel.valid()) return trace_scene(scene, ray, shutter);
    HitState hit{trace_scene(scene, ray, shutter)};
    while_([&] { return hit.hit.load(); },
           [&] {
               if_(accept(hit.load()), [&] { break_(); });
               const auto tmin = maximum(next_float_up(hit.t.load()), 0x1p-126f);
               if_(tmin > ray.t_max, [&] {
                   hit.store(Hit{Bool{false}, Float{ray.t_max}, UInt{~0u}, UInt{~0u}, Float2{runes::float2{}}});
                   break_();
               });
               hit.store(trace_scene(scene, Ray{ray.origin, ray.direction, tmin, ray.t_max}, shutter));
           });
    return hit.load();
}

inline Bool camera_visible(const GeometryResources &scene, const Hit &hit) {
    return (scene.instance_flags->read(hit.instance_index) & CameraInvisible) == 0u;
}

inline Hit trace_camera_scene(const GeometryResources &scene, const Ray &ray, const runes::Float *shutter) {
    if (!scene.has_camera_invisible) return trace_scene(scene, ray, shutter);
    return trace_scene_if(scene, ray, shutter, [&](const Hit &hit) { return camera_visible(scene, hit); });
}

inline Bool occluded_scene(const GeometryResources &scene, const Ray &ray, const runes::Float *shutter = nullptr) {
    if (!scene.accel.valid()) return Bool{false};
    if (scene.moving.empty()) {
        return scene.accel->occluded(ray);
    }
    return trace_scene(scene, ray, shutter).hit;
}
} // namespace sowilo::dsl
