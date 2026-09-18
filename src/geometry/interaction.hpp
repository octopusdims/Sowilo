#pragma once
#include "geometry/triangle.hpp"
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
    Float3 dpdu = runes::float3{};
    Float4 barycentric_derivatives = runes::float4{};
};
inline TriangleData triangle_hit_data(const GpuScene &scene, const Hit &hit, bool derivatives = false) {
    const auto triangle = world_triangle(scene,hit.instance_index,hit.primitive_index);
    const auto b1 = extract<0>(hit.barycentrics), b2 = extract<1>(hit.barycentrics);
    const auto b0 = 1.f - b1 - b2;
    const auto position = triangle.point(b1,b2);
    const auto e1 = triangle.e1, e2 = triangle.e2;
    const auto area_vector = cross3(e1, e2);
    const auto area2 = sqrt(dot3(area_vector, area_vector));
    const auto ng = scale(area_vector, 1.f / area2);
    const auto uv0 = scene.uvs->read(extract<0>(triangle.indices)), uv1 = scene.uvs->read(extract<1>(triangle.indices)),
               uv2 = scene.uvs->read(extract<2>(triangle.indices));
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
        if_else(absolute(determinant) > 1e-9f, [&] {
            result.dpdu = scale(scale(e1, dv2) - scale(e2, dv1), 1.f / determinant);
            result.barycentric_derivatives = make_float4(dv2 / determinant, -dv1 / determinant,
                                                         -du2 / determinant, du1 / determinant);
        }, [&] {
            const Frame frame{ng};
            result.dpdu = frame.tangent;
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
    const auto b0 = 1.f - b1 - b2;
    const auto inverse = affine(scene.inverses,hit.instance_index);
    const auto weighted = scene.instance_flags->read(hit.instance_index) != 0u;
    auto normal = [&](U index) {
        const auto source = scene.normals->read(index);
        Float3 n = data.ng;
        if_(extract<3>(source) != 0.f, [&] {
            n = inverse.transpose_vector(xyz(source));
            if_(!weighted, [&] {
                const auto magnitude = absolute_max(n);
                n = normalized(make_float3(extract<0>(n)/magnitude, extract<1>(n)/magnitude, extract<2>(n)/magnitude));
            });
        });
        return n;
    };
    const auto n0 = normal(extract<0>(data.triangle.indices)), n1 = normal(extract<1>(data.triangle.indices)),
               n2 = normal(extract<2>(data.triangle.indices));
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
        triangle_position_error(scene, hit.instance_index, data.triangle, data.position),
        scene.traversal_error->read(hit.instance_index), raw_ns};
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
