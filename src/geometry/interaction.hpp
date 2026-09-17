#pragma once
#include "scene/gpu_scene.hpp"
#include "surface/scattering.hpp"

namespace sowilo::gpu {

inline UInt triangle_index(const GpuScene &scene, const Hit &hit) {
    return scene.instance_offsets->read(hit.instance_index) + hit.primitive_index;
}
inline Float absolute_max(V3 value) {
    return maximum(absolute(extract<0>(value)),
        maximum(absolute(extract<1>(value)), absolute(extract<2>(value))));
}
inline Float3 triangle_position_error(const GpuScene &scene, U triangle, V3 position) {
    return scene.position_error->read(triangle) + scale(scene.traversal_error->read(triangle), absolute_max(position));
}

// Geometric facts of a triangle hit shared by shading and visibility: world
// position, geometric normal, UVs and the tangent-plane UV gradients that turn
// a ray-cone width into texture footprints.
struct TriangleData {
    Float3 position;
    Float3 ng;
    Float2 uv;
    Float3 grad_u;
    Float3 grad_v;
};
inline TriangleData triangle_hit_data(const GpuScene &scene, const Hit &hit) {
    const auto index = triangle_index(scene, hit);
    const auto p0 = scene.p0->read(index), p1 = scene.p1->read(index), p2 = scene.p2->read(index);
    const auto b1 = extract<0>(hit.barycentrics), b2 = extract<1>(hit.barycentrics);
    const auto b0 = 1.f - b1 - b2;
    const auto position = scale(p0, b0) + scale(p1, b1) + scale(p2, b2);
    const auto e1 = p1 - p0, e2 = p2 - p0;
    const auto area_vector = cross3(e1, e2);
    const auto area2 = sqrt(dot3(area_vector, area_vector));
    const auto ng = scale(area_vector, 1.f / area2);
    const auto uv01 = scene.uv01->read(index);
    const auto uv2 = scene.uv2->read(index);
    const auto u0 = extract<0>(uv01), v0 = extract<1>(uv01);
    const auto u1 = extract<2>(uv01), v1 = extract<3>(uv01);
    const auto u2 = extract<0>(uv2), v2 = extract<1>(uv2);
    const auto uv = make_float2(u0 * b0 + u1 * b1 + u2 * b2, v0 * b0 + v1 * b1 + v2 * b2);
    const auto dual1 = scale(cross3(e2, ng), 1.f / area2);
    const auto dual2 = scale(cross3(ng, e1), 1.f / area2);
    const auto grad_u = scale(dual1, u1 - u0) + scale(dual2, u2 - u0);
    const auto grad_v = scale(dual1, v1 - v0) + scale(dual2, v2 - v0);
    return {position, ng, uv, grad_u, grad_v};
}

// The cone width is a full world-space diameter at this vertex. UV gradients
// turn its conservative tangent-plane footprint into the checker box widths.
inline Surface surface_interaction(const GpuScene &scene, const Hit &hit, V3 wo, F cone_width) {
    const auto index = triangle_index(scene, hit);
    const auto data = triangle_hit_data(scene, hit);
    const auto b1 = extract<0>(hit.barycentrics), b2 = extract<1>(hit.barycentrics);
    const auto b0 = 1.f - b1 - b2;
    Float3 ns = scale(scene.n0->read(index), b0) + scale(scene.n1->read(index), b1) +
                scale(scene.n2->read(index), b2);
    // Weighted source normals may be arbitrarily small. Rescaling before the
    // length calculation preserves their direction without an absolute cutoff.
    const auto normal_scale = absolute_max(ns);
    if_(normal_scale > 0.f, [&] {
        ns = normalized(make_float3(extract<0>(ns) / normal_scale,
            extract<1>(ns) / normal_scale, extract<2>(ns) / normal_scale));
    });
    const Float3 raw_ns = ns;
    if_(dot3(ns, data.ng) < 0.f, [&] { ns = -ns; });
    // A cancelling authored normal interpolation falls back to the geometric normal.
    if_(dot3(ns, ns) < .5f, [&] { ns = data.ng; });
    const auto width = cone_width / maximum(absolute(dot3(data.ng, wo)), 1e-6f);
    return {data.position, data.ng, ns, Float3{wo}, data.uv,
        width * sqrt(dot3(data.grad_u, data.grad_u)), width * sqrt(dot3(data.grad_v, data.grad_v)),
        triangle_position_error(scene, index, data.position), scene.traversal_error->read(index), raw_ns};
}

} // namespace sowilo::gpu
