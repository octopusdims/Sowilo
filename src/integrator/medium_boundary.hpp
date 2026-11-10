#pragma once
#include "core/spectral_sampling.hpp"
#include "integrator/visibility.hpp"
#include "transport/transmittance.hpp"

namespace sowilo::dsl {
// A boundary's sides follow geometry, never interpolated or mapped normals.
inline Float3 boundary_normal(const GeometryResources &scene, const Hit &hit, const runes::Float *shutter = nullptr) {
    const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index, shutter);
    Var<runes::float3> n = triangle.normal();
    const auto flags = scene.instance_flags->read(hit.instance_index);
    Var<bool> flip = (flags & ReverseOrientation) != 0u;
    if_(((flags & SourceOrientation) != 0u) & ((flags & SwapsHandedness) != 0u), [&] { flip.store(!flip.load()); });
    if_(flip.load(), [&] { n.store(-n.load()); });
    return n.load();
}

inline UInt medium_on_side(const GeometryResources &scene, const Hit &hit, V3 n, V3 direction, UInt current) {
    Var<std::uint32_t> result = current;
    if (scene.has_medium_interfaces) {
        const auto b = scene.instance_media->read(hit.instance_index);
        if_((extract<3>(b) & 1u) != 0u, [&] {
            if_else(
                dot3(n, direction) > 0.f, [&] { result.store(extract<1>(b)); }, [&] { result.store(extract<0>(b)); });
        });
    }
    return result.load();
}

inline UInt outgoing_medium(const GeometryResources &scene, const Hit &hit, const Surface &surface, V3 wi,
                            UInt current) {
    Var<std::uint32_t> result = current;
    if (scene.has_medium_interfaces)
        if_(dot3(surface.ng, surface.wo) * dot3(surface.ng, wi) < 0.f,
            [&] { result.store(medium_on_side(scene, hit, surface.ng, wi, current)); });
    return result.load();
}

// Unit direction and world-distance endpoints. The physical segment starts at
// zero; trace_t_min only excludes self intersections and must not shorten it.
// Consumers retain their own stopping rule and response to an opaque boundary.
template <class Continue, class Segment, class Blocked>
void visit_straight_medium_segments(const GeometryResources &scene, const MaterialResources &materials, V3 origin,
                                    V3 direction, F limit, F trace_t_min, F cone_width, F cone_spread,
                                    Var<std::uint32_t> cutout_seed, Var<std::uint32_t> medium,
                                    Var<std::uint32_t> &invalid, const runes::Float *shutter, Continue &&keep_going,
                                    Segment &&segment, Blocked &&blocked) {
    Var<float> start = 0.f, tmin = trace_t_min;
    while_([&] { return keep_going(tmin.load()) & (invalid.load() == 0u); },
           [&] {
               const auto hit = trace_accepted(scene, materials, Ray{origin, direction, tmin.load(), limit}, cone_width,
                                               cone_spread, sampling::pcg_step(cutout_seed), shutter);
               Var<float> end = limit;
               if_(hit.hit, [&] { end.store(hit.t); });
               segment(start.load(), end.load(), medium.load());
               if_(!hit.hit, [&] { break_(); });
               if (scene.has_medium_interfaces) {
                   const auto boundary = scene.instance_media->read(hit.instance_index);
                   // Only a null interface leaves a straight connection unchanged.
                   if_((extract<3>(boundary) & 2u) == 0u, [&] {
                       blocked();
                       break_();
                   });
                   medium.store(
                       medium_on_side(scene, hit, boundary_normal(scene, hit, shutter), direction, medium.load()));
                   start.store(end.load());
                   tmin.store(maximum(next_float_up(end.load()), 0x1p-126f));
               } else {
                   blocked();
                   break_();
               }
           });
}

inline Float3 connection_transmittance(const GeometryResources &scene, const MaterialResources &materials,
                                       const VolumeResources &volumes, const Ray &shadow, F cone_width, F cone_spread,
                                       UInt cutout_seed, Var<std::uint32_t> volume_seed, UInt medium,
                                       Var<std::uint32_t> &invalid, volume::TransmittanceMethod method = {},
                                       const volume::TransmittanceOptions &options = {},
                                       const runes::Float *shutter = nullptr,
                                       const SpectralContext *spectral = nullptr) {
    Var<runes::float3> tr = runes::float3{1, 1, 1};
    if (!scene.has_medium_interfaces && volumes.empty()) {
        if_(!unoccluded(scene, materials, shadow, cone_width, cone_spread, cutout_seed, shutter),
            [&] { tr.store(runes::float3{}); });
        return tr.load();
    }
    const auto length = sqrt(dot3(shadow.direction, shadow.direction));
    const auto direction = scale(shadow.direction, 1.f / length);
    Var<float> limit = ray_max;
    if_(shadow.t_max < ray_max, [&] { limit.store(minimum(shadow.t_max * length, ray_max)); });
    if (!scene.has_medium_interfaces) {
        if_else(
            unoccluded(scene, materials, shadow, cone_width, cone_spread, cutout_seed, shutter),
            [&] {
                if (!volumes.empty())
                    tr.store(volume::transmittance(volumes, shadow.origin, direction, limit.load(), volume_seed.load(),
                                                   invalid, medium, method, options, spectral));
            },
            [&] { tr.store(runes::float3{}); });
        return tr.load();
    }
    visit_straight_medium_segments(
        scene, materials, shadow.origin, direction, limit.load(), shadow.t_min * length, cone_width, cone_spread,
        cutout_seed, medium, invalid, shutter,
        [&](F tmin) { return (tmin < limit.load()) & (volume::absolute_max_component(tr.load()) > 0.f); },
        [&](F start, F end, UInt current_medium) {
            if (!volumes.empty())
                tr.store(tr.load() * volume::transmittance(volumes, shadow.origin + scale(direction, start), direction,
                                                           end - start, sampling::pcg_step(volume_seed), invalid,
                                                           current_medium, method, options, spectral));
        },
        [&] { tr.store(runes::float3{}); });
    return tr.load();
}
} // namespace sowilo::dsl
