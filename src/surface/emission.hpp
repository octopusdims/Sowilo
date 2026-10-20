#pragma once
#include "surface/emission_resources.hpp"
#include "geometry/interaction.hpp"

namespace sowilo::dsl {
inline UInt area_id(const SurfaceEmissionResources &lights, const Hit &hit) {
    Var<std::uint32_t> result = ~0u;
    if (lights.count) {
        const auto first = lights.instance_offsets->read(hit.instance_index);
        if_(first != ~0u, [&] { result.store(first + hit.primitive_index); });
    }
    return result.load();
}
inline Float3 area_emission(const SurfaceEmissionResources &lights, const GeometryResources &scene, const Hit &hit,
                            V3 toward, const runes::Float *shutter = nullptr) {
    Var<runes::float3> radiance = runes::float3{};
    if (!lights.count) return radiance.load();
    const auto id = area_id(lights, hit);
    if_(id != ~0u, [&] {
        const auto value = lights.emission->read(id);
        const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index, shutter);
        const auto ng = geometric_normal(scene, hit.instance_index, triangle, extract<0>(hit.barycentrics),
                                         extract<1>(hit.barycentrics));
        if_((extract<3>(value) != 0.f) | (dot3(ng, toward) > 0.f), [&] { radiance.store(xyz(value)); });
    });
    return radiance.load();
}

} // namespace sowilo::dsl
