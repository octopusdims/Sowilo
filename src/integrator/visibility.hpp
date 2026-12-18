#pragma once
#include "core/shader.hpp"

#include "geometry/ray_query.hpp"
#include "geometry/interaction.hpp"
#include "core/pcg.hpp"
#include "surface/material_resources.hpp"
#include "surface/surface_interaction.hpp"

namespace sowilo::dsl {

inline Float cutout_coverage(const GeometryResources &scene, const MaterialResources &materials, const Hit &hit,
                             Float cone_width, Float cone_spread, const Ray &ray,
                             const runes::Float *shutter = nullptr) {
    const auto program = materials.alpha_programs->read(hit.instance_index);
    Var coverage = 1.f;
    $if (program.count != 0u) {
        const auto ray_length = length(ray.direction);
        const auto extent = cone_width + hit.t * ray_length * cone_spread;
        if (scene.curve_spans.empty()) {
            const auto data = triangle_hit_data(scene, hit, false, shutter);
            const auto cosine = abs(dot(data.ng, ray.direction)) / ray_length;
            const auto width = extent / max(cosine, 1e-6f);
            const auto footprint_u = width * length(data.grad_u);
            const auto footprint_v = width * length(data.grad_v);
            const auto metric =
                projected_uv_metric(data.grad_u, data.grad_v, data.ng, ray.direction / ray_length, extent);
            coverage = texture_value(materials.textures, program, data.uv, footprint_u, footprint_v, metric).x;
        } else {
            const Ray unit_ray{ray.origin, ray.direction * (1.f / ray_length), ray.t_min, ray.t_max};
            const Hit scaled{hit.hit, hit.t * ray_length, hit.instance_index, hit.primitive_index, hit.barycentrics};
            const auto data = surface_interaction(scene, scaled, unit_ray, extent, false, shutter);
            coverage =
                texture_value(materials.textures, program, data.uv, data.footprint_u, data.footprint_v, data.uv_metric)
                    .x;
        }
    };
    return coverage;
}

// Closest hit along the ray under the scene's cutout program, if any. The seed
// feeds a PCG substream so retries never consume the path's main sampler
// dimensions. Advance by one representable t to preserve nearby occluders.
inline Hit trace_accepted(const GeometryResources &scene, const MaterialResources &materials, Ray ray, Float cone_width,
                          Float cone_spread, UInt cutout_seed, const runes::Float *shutter = nullptr,
                          const Bool *camera_ray = nullptr) {
    const bool cutouts = has_feature(materials.features, MaterialFeature::Cutouts);
    const bool camera_visibility = camera_ray && scene.has_camera_invisible;
    if (!cutouts && !camera_visibility) return trace_scene(scene, ray, shutter);
    Var state = cutout_seed;
    return trace_scene_if(scene, ray, shutter, [&](const Hit &hit) -> Bool {
        Var accepted = true;
        if (camera_visibility) accepted = any(!*camera_ray, camera_visible(scene, hit));
        if (cutouts)
            $if (accepted) {
                const auto raw = sampling::pcg_step(state);
                const auto u = sowilo::dsl::unit_float(raw);
                const auto coverage = cutout_coverage(scene, materials, hit, cone_width, cone_spread, ray, shutter);
                accepted = u < coverage;
            };
        return accepted;
    });
}

// Shadow occlusion with the same cutout semantics: rejection lets the ray pass
// to the next candidate, so an occluder only blocks when its coverage wins.
inline Bool unoccluded(const GeometryResources &scene, const MaterialResources &materials, Ray shadow, Float cone_width,
                       Float cone_spread, UInt cutout_seed, const runes::Float *shutter = nullptr) {
    if (!scene.accel.valid()) return true;
    if (!has_feature(materials.features, MaterialFeature::Cutouts)) return !occluded_scene(scene, shadow, shutter);
    const auto hit = trace_accepted(scene, materials, shadow, cone_width, cone_spread, cutout_seed, shutter);
    return !hit.hit;
}

} // namespace sowilo::dsl
