#pragma once
#include "light/area.hpp"
#include "geometry/ray_offset.hpp"
#include "scene/gpu_scene.hpp"
#include "sampling/pdf.hpp"
#include "geometry/interaction.hpp"

namespace sowilo::gpu {
struct AreaSample {
    Float3 position, normal, radiance;
    Pdf pdf;
    Bool double_sided;
    Float3 position_error = runes::float3{};
    Float3 traversal_error = runes::float3{};
    Hit hit{Bool{false}, Float{0.f}, UInt{0u}, UInt{0u}, Float2{runes::float2{}}};
};
inline UInt area_id(const GpuAreaLights &lights, const Hit &hit) {
    UInt result = ~0u;
    if (lights.count) {
        const auto first = lights.instance_offsets->read(hit.instance_index);
        if_(first != ~0u, [&] { result = first + hit.primitive_index; });
    }
    return result;
}
inline AreaSample sample_area(const GpuAreaLights &lights, const GpuScene &scene, U choice, F u, F v) {
    AreaSample result{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}}, area_pdf(Float{0.f}),
                      Bool{false}};
    if (!lights.count) return result;
    if_(choice < lights.count, [&] {
        const auto reference = lights.triangles->read(choice);
        const auto instance = extract<0>(reference);
        const auto triangle = world_triangle(scene, instance, extract<1>(reference));
        const auto root = sqrt(u);
        const auto b1 = root * (1.f - v), b2 = root * v;
        const auto emission = lights.emission->read(choice);
        result.position = triangle.point(b1, b2);
        result.normal = geometric_normal(scene, instance, triangle, b1, b2);
        result.position_error = triangle_position_error(scene, instance, triangle, result.position);
        result.traversal_error = scene.traversal_error->read(instance);
        result.radiance = xyz(emission);
        result.pdf = area_pdf(lights.inverse_area->read(choice));
        result.double_sided = extract<3>(emission) != 0.f;
        result.hit = Hit{Bool{true}, Float{0.f}, instance, extract<1>(reference), make_float2(b1, b2)};
    });
    return result;
}
inline Float3 area_emission(const GpuAreaLights &lights, const GpuScene &scene, const Hit &hit, V3 toward) {
    Float3 radiance = runes::float3{};
    if (!lights.count) return radiance;
    const auto id = area_id(lights, hit);
    if_(id != ~0u, [&] {
        const auto value = lights.emission->read(id);
        const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index);
        const auto ng = geometric_normal(scene, hit.instance_index, triangle, extract<0>(hit.barycentrics),
                                         extract<1>(hit.barycentrics));
        if_((extract<3>(value) != 0.f) | (dot3(ng, toward) > 0.f), [&] { radiance = xyz(value); });
    });
    return radiance;
}

// The unnormalized direction parameterizes the offset-to-offset segment.
// Its t range is [0, next_float_down(1)], not [0, world_distance]. These offsets
// are for visibility only; the PDF Jacobian uses the original surface points.
inline Ray area_shadow_ray(V3 point, V3 geometric_normal, V3 light_position, V3 light_normal, V3 wi, V3 origin_error,
                           V3 endpoint_error, V3 endpoint_traversal_error) {
    const auto origin = offset_ray_origin(point, geometric_normal, wi, origin_error);
    const auto delta = light_position - origin;
    // A connection endpoint is reached as origin + direction*t. Bounding the
    // absolute origin and direction also covers their traversal transforms.
    const auto connection_scale = absolute_max(origin) + absolute_max(delta);
    const auto error = endpoint_error + scale(endpoint_traversal_error, connection_scale);
    const auto endpoint = offset_ray_origin(light_position, light_normal, -wi, error);
    return Ray{origin, endpoint - origin, Float{0.f}, next_float_down(Float{1.f})};
}
} // namespace sowilo::gpu
