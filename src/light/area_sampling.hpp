#pragma once
#include "light/area.hpp"
#include "geometry/ray_offset.hpp"
#include "scene/gpu_scene.hpp"
#include "core/pdf.hpp"
#include "geometry/interaction.hpp"

namespace sowilo::gpu {
struct AreaSample {
    Var<runes::float3> position, normal, radiance;
    PdfState pdf;
    Var<bool> double_sided;
    Var<runes::float3> position_error = runes::float3{};
    Var<runes::float3> traversal_error = runes::float3{};
    HitState hit{Bool{false}, Float{0.f}, UInt{0u}, UInt{0u}, Float2{runes::float2{}}};
    void store(const AreaSample &other) {
        position.store(other.position.load());
        normal.store(other.normal.load());
        radiance.store(other.radiance.load());
        pdf.store(other.pdf.load());
        double_sided.store(other.double_sided.load());
        position_error.store(other.position_error.load());
        traversal_error.store(other.traversal_error.load());
        hit.store(other.hit.load());
    }
};
inline UInt area_id(const GpuAreaLights &lights, const Hit &hit) {
    Var<std::uint32_t> result = ~0u;
    if (lights.count) {
        const auto first = lights.instance_offsets->read(hit.instance_index);
        if_(first != ~0u, [&] { result.store(first + hit.primitive_index); });
    }
    return result.load();
}
inline AreaSample sample_area(const GpuAreaLights &lights, const GpuScene &scene, U choice, F u, F v,
                              const runes::Float *shutter = nullptr) {
    AreaSample result{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}}, area_pdf(Float{0.f}),
                      Bool{false}};
    if (!lights.count) return result;
    if_(choice < lights.count, [&] {
        const auto reference = lights.triangles->read(choice);
        const auto instance = extract<0>(reference);
        const auto triangle = world_triangle(scene, instance, extract<1>(reference), shutter);
        const auto root = sqrt(u);
        const auto b1 = root * (1.f - v), b2 = root * v;
        const auto emission = lights.emission->read(choice);
        result.position.store(triangle.point(b1, b2));
        result.normal.store(geometric_normal(scene, instance, triangle, b1, b2));
        result.position_error.store(triangle_position_error(scene, instance, triangle, result.position.load()));
        result.traversal_error.store(scene.traversal_error->read(instance));
        result.radiance.store(xyz(emission));
        result.pdf.store(area_pdf(lights.inverse_area->read(choice)));
        result.double_sided.store(extract<3>(emission) != 0.f);
        result.hit.store(Hit{Bool{true}, Float{0.f}, instance, extract<1>(reference), make_float2(b1, b2)});
    });
    return result;
}
inline Float3 area_emission(const GpuAreaLights &lights, const GpuScene &scene, const Hit &hit, V3 toward,
                            const runes::Float *shutter = nullptr) {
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
