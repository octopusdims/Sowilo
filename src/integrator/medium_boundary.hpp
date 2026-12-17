#pragma once
#include "core/shader.hpp"
#include "core/spectral_sampling.hpp"
#include "integrator/visibility.hpp"
#include "transport/transmittance.hpp"

namespace sowilo::dsl {
// A boundary's sides follow geometry, never interpolated or mapped normals.
inline Float3 boundary_normal(const GeometryResources &scene, const Hit &hit, const runes::Float *shutter = nullptr) {
    const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index, shutter);
    Var n = triangle.normal();
    const auto flags = scene.instance_flags->read(hit.instance_index);
    Var flip = (flags & ReverseOrientation) != 0u;
    $if (all((flags & SourceOrientation) != 0u, (flags & SwapsHandedness) != 0u)) {
        flip = !flip;
    };
    $if (flip) {
        n = -n;
    };
    return n;
}

inline UInt medium_on_side(const GeometryResources &scene, const Hit &hit, Float3 n, Float3 direction, UInt current) {
    Var result = current;
    if (scene.has_medium_interfaces) {
        const auto b = scene.instance_media->read(hit.instance_index);
        $if ((b.w & 1u) != 0u) {
            $if (dot(n, direction) > 0.f) {
                result = b.y;
            } $else {
                result = b.x;
            };
        };
    }
    return result;
}

inline UInt outgoing_medium(const GeometryResources &scene, const Hit &hit, const Surface &surface, Float3 wi,
                            UInt current) {
    Var result = current;
    if (scene.has_medium_interfaces)
        $if (dot(surface.ng, surface.wo) * dot(surface.ng, wi) < 0.f) {
            result = medium_on_side(scene, hit, surface.ng, wi, current);
        };
    return result;
}

// Unit direction and world-distance endpoints. The physical segment starts at
// zero; trace_t_min only excludes self intersections and must not shorten it.
// Consumers retain their own stopping rule and response to an opaque boundary.
template <class Continue, class Segment, class Blocked>
void visit_straight_medium_segments(const GeometryResources &scene, const MaterialResources &materials, Float3 origin,
                                    Float3 direction, Float limit, Float trace_t_min, Float cone_width,
                                    Float cone_spread, Var<std::uint32_t> cutout_seed, Var<std::uint32_t> medium,
                                    Var<std::uint32_t> &invalid, const runes::Float *shutter, Continue &&keep_going,
                                    Segment &&segment, Blocked &&blocked) {
    Var start = 0.f, tmin = trace_t_min;
    $while (all(keep_going(tmin), invalid == 0u)) {
        const auto hit = trace_accepted(scene, materials, Ray{origin, direction, tmin, limit}, cone_width, cone_spread,
                                        sampling::pcg_step(cutout_seed), shutter);
        Var end = limit;
        $if (hit.hit) {
            end = hit.t;
        };
        segment(start, end, medium);
        $if (!hit.hit) {
            $break;
        };
        if (scene.has_medium_interfaces) {
            const auto boundary = scene.instance_media->read(hit.instance_index);
            // Only a null interface leaves a straight connection unchanged.
            $if ((boundary.w & 2u) == 0u) {
                blocked();
                $break;
            };
            medium = medium_on_side(scene, hit, boundary_normal(scene, hit, shutter), direction, medium);
            start = end;
            tmin = max(next_float_up(end), 0x1p-126f);
        } else {
            blocked();
            $break;
        }
    };
}

inline Float3 connection_transmittance(const GeometryResources &scene, const MaterialResources &materials,
                                       const VolumeResources &volumes, const Ray &shadow, Float cone_width,
                                       Float cone_spread, UInt cutout_seed, Var<std::uint32_t> volume_seed, UInt medium,
                                       Var<std::uint32_t> &invalid, volume::TransmittanceMethod method = {},
                                       const volume::TransmittanceOptions &options = {},
                                       const runes::Float *shutter = nullptr, const SpectralContext *spectral = nullptr,
                                       Var<unsigned> *end_medium = nullptr) {
    Var tr = runes::float3{1, 1, 1};
    if (!scene.has_medium_interfaces && volumes.empty()) {
        $if (!unoccluded(scene, materials, shadow, cone_width, cone_spread, cutout_seed, shutter)) {
            tr = runes::float3{};
        };
        return tr;
    }
    const auto ray_length = length(shadow.direction);
    const auto direction = shadow.direction * (1.f / ray_length);
    Var limit = ray_max;
    $if (shadow.t_max < ray_max) {
        limit = min(shadow.t_max * ray_length, ray_max);
    };
    if (!scene.has_medium_interfaces) {
        $if (unoccluded(scene, materials, shadow, cone_width, cone_spread, cutout_seed, shutter)) {
            if (!volumes.empty())
                tr = volume::transmittance(volumes, shadow.origin, direction, limit, volume_seed, invalid, medium,
                                           method, options, spectral);
        } $else {
            tr = runes::float3{};
        };
        return tr;
    }
    visit_straight_medium_segments(
        scene, materials, shadow.origin, direction, limit, shadow.t_min * ray_length, cone_width, cone_spread, cutout_seed,
        medium, invalid, shutter,
        [&](Float tmin) { return all(tmin < limit, absolute_max(tr) > 0.f); },
        [&](Float start, Float end, UInt current_medium) {
            if (end_medium) *end_medium = current_medium;
            if (!volumes.empty())
                tr *= volume::transmittance(volumes, shadow.origin + direction * start, direction, end - start,
                                            sampling::pcg_step(volume_seed), invalid, current_medium, method, options,
                                            spectral);
        },
        [&] { tr = runes::float3{}; });
    return tr;
}
} // namespace sowilo::dsl
