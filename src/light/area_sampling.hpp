#pragma once
#include "light/area_distribution.hpp"
#include "geometry/ray_offset.hpp"
#include "scene/gpu_scene.hpp"
#include "sampler/pdf.hpp"
#include "geometry/interaction.hpp"
#include "sampler/pcg.hpp"

namespace sowilo::gpu {
// Exact high half of a uint32 product using only portable uint32 operations.
inline UInt multiply_high(U a, U b) {
    const auto a0 = a & 0xffffu, a1 = a >> 16u;
    const auto b0 = b & 0xffffu, b1 = b >> 16u;
    const auto low = a0 * b0;
    const auto first = a1 * b0 + (low >> 16u);
    const auto second = a0 * b1 + (first & 0xffffu);
    return a1 * b1 + (first >> 16u) + (second >> 16u);
}

// Lemire's multiply-high/rejection mapping. Uniform uint32 draws give a uniform
// index without float bucket rounding. PCG retries use a dedicated local state
// seeded from the reserved draw, preserving the main path's eight dimensions.
// The substream is deterministic pseudorandomness, not independent new entropy.
inline UInt select_light_source(const LightSourceSelection &sources, U first_raw) {
    if (!sources.count) return UInt{~std::uint32_t{0}};
    const auto threshold = (0u - sources.count) % sources.count;
    UInt word = first_raw;
    UInt local_state = first_raw ^ 0x85ebca6bu;
    UInt result = multiply_high(word, UInt{sources.count});
    while_([&] { return word * sources.count < threshold; }, [&] {
        word = sampling::pcg_step(local_state);
        result = multiply_high(word, UInt{sources.count});
    });
    return result;
}

struct AreaSample {
    Float3 position, normal, radiance;
    Pdf pdf;
    Bool double_sided;
    Float3 position_error = runes::float3{};
    Float3 traversal_error = runes::float3{};
};
inline Float3 triangle_normal(const GpuScene &scene, U triangle) {
    return normalized(cross3(scene.p1->read(triangle) - scene.p0->read(triangle),
                              scene.p2->read(triangle) - scene.p0->read(triangle)));
}
inline AreaSample sample_area(const GpuAreaLights &lights, const GpuScene &scene, U choice, F u, F v) {
    AreaSample result{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}},
                      area_pdf(Float{0.f}), Bool{false}};
    if (!lights.count) return result;
    if_(choice < lights.count, [&] {
        const auto triangle = lights.triangles->read(choice);
        const auto root = sqrt(u);
        const auto b0 = 1.f - root, b1 = root * (1.f - v), b2 = root * v;
        const auto emission = lights.emission->read(triangle);
        result.position = scale(scene.p0->read(triangle), b0) + scale(scene.p1->read(triangle), b1) +
                          scale(scene.p2->read(triangle), b2);
        result.normal = triangle_normal(scene, triangle);
        result.position_error = triangle_position_error(scene, triangle, result.position);
        result.traversal_error = scene.traversal_error->read(triangle);
        result.radiance = xyz(emission);
        result.pdf = area_pdf(lights.inverse_area->read(triangle));
        result.double_sided = extract<3>(emission) != 0.f;
    });
    return result;
}
inline Float3 area_emission(const GpuAreaLights &lights, const GpuScene &scene, U triangle, V3 toward) {
    Float3 radiance = runes::float3{};
    if (!lights.count) return radiance;
    if_(triangle < static_cast<std::uint32_t>(lights.emission.size()), [&] {
        const auto value = lights.emission->read(triangle);
        if_((extract<3>(value) != 0.f) | (dot3(triangle_normal(scene, triangle), toward) > 0.f),
            [&] { radiance = xyz(value); });
    });
    return radiance;
}

// Both MIS competitors include the probability of selecting their source.
// Area densities must first pass through area_to_solid_angle.
inline Pdf selected_light_pdf(const Pdf &conditional, float source_probability) {
    Float density = 0.f;
    if_(has_measure(conditional, PdfMeasure::SolidAngle), [&] {
        density = conditional.value * source_probability;
    });
    return solid_angle_pdf(density);
}

// The unnormalized direction parameterizes the offset-to-offset segment.
// Its t range is [0, next_float_down(1)], not [0, world_distance]. These offsets
// are for visibility only; the PDF Jacobian uses the original surface points.
inline Ray area_shadow_ray(V3 point, V3 geometric_normal, V3 light_position, V3 light_normal, V3 wi,
    V3 origin_error, V3 endpoint_error, V3 endpoint_traversal_error) {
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
