#pragma once
#include "integrator/visibility.hpp"
#include "volume/transmittance.hpp"

namespace sowilo::gpu {
// A boundary's sides follow geometry, never interpolated or mapped normals.
inline Float3 boundary_normal(const GpuScene &scene, const Hit &hit) {
    const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index);
    auto n = triangle.normal();
    const auto flags = scene.instance_flags->read(hit.instance_index);
    Bool flip = (flags & ReverseOrientation) != 0u;
    if_(((flags & SourceOrientation) != 0u) & ((flags & SwapsHandedness) != 0u), [&] { flip = !flip; });
    if_(flip, [&] { n = -n; });
    return n;
}

inline UInt medium_on_side(const GpuScene &scene, const Hit &hit, V3 n, V3 direction, UInt current) {
    UInt result = current;
    if (scene.has_medium_interfaces) {
        const auto b = scene.instance_media->read(hit.instance_index);
        if_((extract<3>(b) & 1u) != 0u, [&] {
            if_else(dot3(n, direction) > 0.f, [&] { result = extract<1>(b); }, [&] { result = extract<0>(b); });
        });
    }
    return result;
}

inline UInt outgoing_medium(const GpuScene &scene, const Hit &hit, const Surface &surface, V3 wi, UInt current) {
    UInt result = current;
    if (scene.has_medium_interfaces)
        if_(dot3(surface.ng, surface.wo) * dot3(surface.ng, wi) < 0.f,
            [&] { result = medium_on_side(scene, hit, surface.ng, wi, current); });
    return result;
}

inline Float3 connection_transmittance(const GpuScene &scene, const GpuMaterials &materials, const GpuVolumes &volumes,
                                       const Ray &shadow, F cone_width, F cone_spread, UInt cutout_seed,
                                       UInt volume_seed, UInt medium, UInt &invalid,
                                       volume::TransmittanceMethod method = {},
                                       const volume::TransmittanceOptions &options = {}) {
    Float3 tr = runes::float3{1, 1, 1};
    if (!scene.has_medium_interfaces && volumes.regions.empty()) {
        if_(!unoccluded(scene, materials, shadow, cone_width, cone_spread, cutout_seed), [&] { tr = runes::float3{}; });
        return tr;
    }
    const auto length = sqrt(dot3(shadow.direction, shadow.direction));
    const auto direction = scale(shadow.direction, 1.f / length);
    Float limit = ray_max;
    if_(shadow.t_max < ray_max, [&] { limit = minimum(shadow.t_max * length, ray_max); });
    if (!scene.has_medium_interfaces) {
        if_else(
            unoccluded(scene, materials, shadow, cone_width, cone_spread, cutout_seed),
            [&] {
                if (!volumes.regions.empty())
                    tr = volume::transmittance(volumes, shadow.origin, direction, limit, volume_seed, invalid, medium,
                                               method, options);
            },
            [&] { tr = runes::float3{}; });
        return tr;
    }
    Float start = 0.f, tmin = shadow.t_min * length;
    while_([&] { return (tmin < limit) & (volume::absolute_max_component(tr) > 0.f) & (invalid == 0u); },
           [&] {
               const auto hit = trace_accepted(scene, materials, Ray{shadow.origin, direction, tmin, limit}, cone_width,
                                               cone_spread, sampling::pcg_step(cutout_seed));
               Float end = limit;
               if_(hit.hit, [&] { end = hit.t; });
               if (!volumes.regions.empty())
                   tr = tr * volume::transmittance(volumes, shadow.origin + scale(direction, start), direction,
                                                   end - start, sampling::pcg_step(volume_seed), invalid, medium,
                                                   method, options);
               if_(!hit.hit, [&] { break_(); });
               const auto boundary = scene.instance_media->read(hit.instance_index);
               // A refracting surface blocks a straight NEE connection. Only a null
               // interface leaves that connection unchanged and can be skipped here.
               if_((extract<3>(boundary) & 2u) == 0u, [&] {
                   tr = runes::float3{};
                   break_();
               });
               medium = medium_on_side(scene, hit, boundary_normal(scene, hit), direction, medium);
               start = end;
               tmin = maximum(next_float_up(end), 0x1p-126f);
           });
    return tr;
}
} // namespace sowilo::gpu
