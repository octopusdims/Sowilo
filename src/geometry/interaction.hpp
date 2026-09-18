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
    Float3 dpdu = runes::float3{}, dpdv = runes::float3{};
    Float4 barycentric_derivatives = runes::float4{};
};
inline TriangleData triangle_hit_data(const GpuScene &scene, const Hit &hit, bool derivatives = false) {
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
    TriangleData result{position, ng, uv, grad_u, grad_v};
    if (derivatives) {
        const auto du1 = u1 - u0, du2 = u2 - u0, dv1 = v1 - v0, dv2 = v2 - v0;
        const auto determinant = du1 * dv2 - du2 * dv1;
        if_else(absolute(determinant) > 1e-9f, [&] {
            result.dpdu = scale(scale(e1, dv2) - scale(e2, dv1), 1.f / determinant);
            result.dpdv = scale(scale(e2, du1) - scale(e1, du2), 1.f / determinant);
            result.barycentric_derivatives = make_float4(dv2 / determinant, -dv1 / determinant,
                                                         -du2 / determinant, du1 / determinant);
        }, [&] {
            const Frame frame{ng};
            result.dpdu = frame.tangent; result.dpdv = frame.bitangent;
        });
    }
    return result;
}

// The cone width is a full world-space diameter at this vertex. UV gradients
// turn its conservative tangent-plane footprint into the checker box widths.
inline Surface surface_interaction(const GpuScene &scene, const Hit &hit, V3 wo, F cone_width,
                                   bool derivatives = false) {
    const auto index = triangle_index(scene, hit);
    const auto data = triangle_hit_data(scene, hit, derivatives);
    const auto b1 = extract<0>(hit.barycentrics), b2 = extract<1>(hit.barycentrics);
    const auto b0 = 1.f - b1 - b2;
    const auto n0 = scene.n0->read(index), n1 = scene.n1->read(index), n2 = scene.n2->read(index);
    Float3 ns = scale(n0, b0) + scale(n1, b1) + scale(n2, b2);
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
    Surface result{data.position, data.ng, ns, Float3{wo}, data.uv,
        width * sqrt(dot3(data.grad_u, data.grad_u)), width * sqrt(dot3(data.grad_v, data.grad_v)),
        triangle_position_error(scene, index, data.position), scene.traversal_error->read(index), raw_ns};
    if (derivatives) {
        // Source normal maps use an orthogonal, right-handed shading frame.
        result.dpdv = cross3(ns, data.dpdu);
        result.dpdu = cross3(result.dpdv, ns);
        if_(dot3(result.dpdu, result.dpdu) < 1e-20f, [&] {
            const Frame frame{ns};
            result.dpdu = frame.tangent; result.dpdv = frame.bitangent;
        });
        const auto d = data.barycentric_derivatives;
        result.dndu = scale(n1 - n0, extract<0>(d)) + scale(n2 - n0, extract<1>(d));
        result.dndv = scale(n1 - n0, extract<2>(d)) + scale(n2 - n0, extract<3>(d));
        if_(dot3(raw_ns, ns) < 0.f, [&] { result.dndu = -result.dndu; result.dndv = -result.dndv; });
    }
    return result;
}

} // namespace sowilo::gpu
