#pragma once
#include "geometry/normals.hpp"
#include "surface/scattering.hpp"

namespace sowilo::gpu {

// Geometric facts of a triangle hit shared by shading and visibility: world
// position, geometric normal, UVs and the tangent-plane UV gradients that turn
// a ray-cone width into texture footprints.
struct TriangleData {
    WorldTriangle triangle;
    Float3 position;
    Float3 ng;
    Float2 uv;
    Float3 grad_u;
    Float3 grad_v;
    Var<runes::float3> dpdu = runes::float3{};
    Var<runes::float4> barycentric_derivatives = runes::float4{};
};
inline TriangleData triangle_hit_data(const GpuScene &scene, const Hit &hit, bool derivatives = false) {
    const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index);
    const auto b1 = extract<0>(hit.barycentrics), b2 = extract<1>(hit.barycentrics);
    const auto b0 = 1.f - b1 - b2;
    const auto position = triangle.point(b1, b2);
    const auto e1 = triangle.e1, e2 = triangle.e2;
    const auto area_vector = cross3(e1, e2);
    const auto area2 = sqrt(dot3(area_vector, area_vector));
    const auto ng = scale(area_vector, 1.f / area2);
    const auto triangle_uvs = (scene.instance_flags->read(hit.instance_index) & TriangleUVs) != 0u;
    auto corner_uv = [&](U index, runes::float2 fallback) {
        Var<runes::float2> uv = scene.uvs->read(index);
        const auto attributes = cast<unsigned>(extract<3>(scene.normals->read(index)));
        if_(triangle_uvs & ((attributes & authored_uv_bit) == 0u), [&] { uv.store(fallback); });
        return uv.load();
    };
    const auto uv0 = corner_uv(extract<0>(triangle.indices), {0, 0}),
               uv1 = corner_uv(extract<1>(triangle.indices), {1, 0}),
               uv2 = corner_uv(extract<2>(triangle.indices), {1, 1});
    const auto u0 = extract<0>(uv0), v0 = extract<1>(uv0);
    const auto u1 = extract<0>(uv1), v1 = extract<1>(uv1);
    const auto u2 = extract<0>(uv2), v2 = extract<1>(uv2);
    const auto uv = make_float2(u0 * b0 + u1 * b1 + u2 * b2, v0 * b0 + v1 * b1 + v2 * b2);
    const auto dual1 = scale(cross3(e2, ng), 1.f / area2);
    const auto dual2 = scale(cross3(ng, e1), 1.f / area2);
    const auto grad_u = scale(dual1, u1 - u0) + scale(dual2, u2 - u0);
    const auto grad_v = scale(dual1, v1 - v0) + scale(dual2, v2 - v0);
    TriangleData result{triangle, position, ng, uv, grad_u, grad_v};
    if (derivatives) {
        const auto du1 = u1 - u0, du2 = u2 - u0, dv1 = v1 - v0, dv2 = v2 - v0;
        const auto determinant = du1 * dv2 - du2 * dv1;
        if_else(
            absolute(determinant) > 1e-9f,
            [&] {
                result.dpdu.store(scale(scale(e1, dv2) - scale(e2, dv1), 1.f / determinant));
                result.barycentric_derivatives.store(
                    make_float4(dv2 / determinant, -dv1 / determinant, -du2 / determinant, du1 / determinant));
            },
            [&] {
                const Frame frame{ng};
                result.dpdu.store(frame.tangent.load());
            });
    }
    return result;
}

// The cone width is a full world-space diameter at this vertex. UV gradients
// turn its conservative tangent-plane footprint into the checker box widths.
inline Surface surface_interaction(const GpuScene &scene, const Hit &hit, V3 wo, F cone_width,
                                   bool derivatives = false) {
    const auto data = triangle_hit_data(scene, hit, derivatives);
    const auto b1 = extract<0>(hit.barycentrics), b2 = extract<1>(hit.barycentrics);
    const auto normals = triangle_normals(scene, hit.instance_index, data.triangle, b1, b2);
    const auto ns = normals.ns;
    const auto width = cone_width / maximum(absolute(dot3(normals.ng, wo)), 1e-6f);
    Surface result{data.position,
                   normals.ng,
                   ns,
                   Float3{wo},
                   data.uv,
                   width * sqrt(dot3(data.grad_u, data.grad_u)),
                   width * sqrt(dot3(data.grad_v, data.grad_v)),
                   triangle_position_error(scene, hit.instance_index, data.triangle, data.position),
                   scene.traversal_error->read(hit.instance_index),
                   normals.raw_ns};
    if (derivatives) {
        // Source normal maps use an orthogonal, right-handed shading frame.
        result.dpdv.store(cross3(ns, data.dpdu.load()));
        result.dpdu.store(cross3(result.dpdv.load(), ns));
        if_(dot3(result.dpdu.load(), result.dpdu.load()) < 1e-20f, [&] {
            const Frame frame{ns};
            result.dpdu.store(frame.tangent.load());
            result.dpdv.store(frame.bitangent.load());
        });
        const auto d = data.barycentric_derivatives.load();
        result.dndu.store(scale(normals.n1 - normals.n0, extract<0>(d)) +
                          scale(normals.n2 - normals.n0, extract<1>(d)));
        result.dndv.store(scale(normals.n1 - normals.n0, extract<2>(d)) +
                          scale(normals.n2 - normals.n0, extract<3>(d)));
        if_(dot3(normals.raw_ns, ns) < 0.f, [&] {
            result.dndu.store(-result.dndu.load());
            result.dndv.store(-result.dndv.load());
        });
    }
    return result;
}

} // namespace sowilo::gpu
