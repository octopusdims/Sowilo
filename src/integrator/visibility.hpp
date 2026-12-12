#pragma once

#include "geometry/ray_query.hpp"
#include "geometry/interaction.hpp"
#include "core/pcg.hpp"
#include "surface/material_resources.hpp"
#include "surface/surface_interaction.hpp"

namespace sowilo::dsl {

inline Float cutout_coverage(const GeometryResources &scene, const MaterialResources &materials, const Hit &hit,
                             F cone_width, F cone_spread, const Ray &ray, const runes::Float *shutter = nullptr) {
    const auto program = materials.alpha_programs->read(hit.instance_index);
    Var<float> coverage = 1.f;
    if_(program.count != 0u, [&] {
        const auto ray_length = sqrt(dot3(ray.direction, ray.direction));
        const auto extent = cone_width + hit.t * ray_length * cone_spread;
        if (scene.curve_spans.empty()) {
            const auto data = triangle_hit_data(scene, hit, false, shutter);
            const auto cosine = absolute(dot3(data.ng, ray.direction)) / ray_length;
            const auto width = extent / maximum(cosine, 1e-6f);
            const auto footprint_u = width * sqrt(dot3(data.grad_u, data.grad_u));
            const auto footprint_v = width * sqrt(dot3(data.grad_v, data.grad_v));
            coverage.store(extract<0>(texture_value(materials.textures, program, data.uv, footprint_u, footprint_v)));
        } else {
            const Ray unit_ray{ray.origin, scale(ray.direction, 1.f / ray_length), ray.t_min, ray.t_max};
            const Hit scaled{hit.hit, hit.t * ray_length, hit.instance_index, hit.primitive_index, hit.barycentrics};
            const auto data = surface_interaction(scene, scaled, unit_ray, extent, false, shutter);
            coverage.store(extract<0>(texture_value(materials.textures, program, data.uv, data.footprint_u,
                                                   data.footprint_v)));
        }
    });
    return coverage.load();
}

// Closest hit along the ray under the scene's cutout program, if any. The seed
// feeds a PCG substream so retries never consume the path's main sampler
// dimensions. Advance by one representable t to preserve nearby occluders.
inline Hit trace_accepted(const GeometryResources &scene, const MaterialResources &materials, Ray ray, F cone_width,
                          F cone_spread, UInt cutout_seed, const runes::Float *shutter = nullptr) {
    if (!scene.accel.valid()) return {Bool{false}, Float{ray.t_max}, UInt{0u}, UInt{0u}, Float2{runes::float2{}}};
    HitState hit{trace_scene(scene, ray, shutter)};
    if (has_feature(materials.features, MaterialFeature::Cutouts)) {
        Var<std::uint32_t> state = cutout_seed;
        while_([&] { return hit.hit.load(); },
               [&] {
                   const auto raw = sampling::pcg_step(state);
                   const auto u = sowilo::dsl::unit_float(raw);
                   const auto coverage =
                       cutout_coverage(scene, materials, hit.load(), cone_width, cone_spread, ray, shutter);
                   if_(u < coverage, [&] { break_(); });
                   // Keep progress at t=0 even when the ray unit flushes subnormals.
                   const auto tmin = maximum(next_float_up(hit.t.load()), 0x1p-126f);
                   if_(tmin > ray.t_max, [&] {
                       hit.hit.store(false);
                       break_();
                   });
                   hit.store(trace_scene(scene, Ray{ray.origin, ray.direction, tmin, ray.t_max}, shutter));
               });
    }
    return hit.load();
}

// Shadow occlusion with the same cutout semantics: rejection lets the ray pass
// to the next candidate, so an occluder only blocks when its coverage wins.
inline Bool unoccluded(const GeometryResources &scene, const MaterialResources &materials, Ray shadow, F cone_width,
                       F cone_spread, UInt cutout_seed, const runes::Float *shutter = nullptr) {
    if (!scene.accel.valid()) return Bool{true};
    if (!has_feature(materials.features, MaterialFeature::Cutouts)) return !occluded_scene(scene, shadow, shutter);
    const auto hit = trace_accepted(scene, materials, shadow, cone_width, cone_spread, cutout_seed, shutter);
    return !hit.hit;
}

} // namespace sowilo::dsl
