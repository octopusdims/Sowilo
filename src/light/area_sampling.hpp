#pragma once
#include "surface/emission.hpp"
#include "light/area.hpp"
#include "geometry/ray_offset.hpp"
#include "geometry/resources.hpp"
#include "geometry/ray_state.hpp"
#include "core/pdf.hpp"
#include "geometry/interaction.hpp"

namespace sowilo::dsl {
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
inline AreaSample sample_area(const AreaLightResources &lights, const GeometryResources &scene, U choice, F u, F v,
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
} // namespace sowilo::dsl
