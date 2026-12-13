#pragma once
#include "core/shader.hpp"
#include "geometry/normals.hpp"

namespace sowilo::dsl {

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
inline TriangleData triangle_hit_data(const GeometryResources &scene, const Hit &hit, bool derivatives = false,
                                      const runes::Float *shutter = nullptr) {
    const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index, shutter);
    const auto b1 = hit.barycentrics.x, b2 = hit.barycentrics.y;
    const auto b0 = 1.f - b1 - b2;
    const auto position = triangle.point(b1, b2);
    const auto e1 = triangle.e1, e2 = triangle.e2;
    const auto area_vector = cross3(e1, e2);
    const auto area2 = sqrt(dot3(area_vector, area_vector));
    const auto ng = area_vector * (1.f / area2);
    const auto triangle_uvs = (scene.instance_flags->read(hit.instance_index) & TriangleUVs) != 0u;
    auto corner_uv = [&](UInt index, runes::float2 fallback) {
        Var uv = runes::float2{};
        if (!scene.uvs.empty()) uv = scene.uvs->read(index);
        const auto attributes = cast<unsigned>(scene.normals->read(index).w);
        $if (all(triangle_uvs, (attributes & authored_uv_bit) == 0u)) {
            uv = fallback;
        };
        return def(uv);
    };
    const auto uv0 = corner_uv(triangle.indices.x, {0, 0}), uv1 = corner_uv(triangle.indices.y, {1, 0}),
               uv2 = corner_uv(triangle.indices.z, {1, 1});
    const auto u0 = uv0.x, v0 = uv0.y;
    const auto u1 = uv1.x, v1 = uv1.y;
    const auto u2 = uv2.x, v2 = uv2.y;
    const auto uv = make_float2(u0 * b0 + u1 * b1 + u2 * b2, v0 * b0 + v1 * b1 + v2 * b2);
    const auto dual1 = cross3(e2, ng) * (1.f / area2);
    const auto dual2 = cross3(ng, e1) * (1.f / area2);
    const auto grad_u = dual1 * (u1 - u0) + dual2 * (u2 - u0);
    const auto grad_v = dual1 * (v1 - v0) + dual2 * (v2 - v0);
    TriangleData result{triangle, position, ng, uv, grad_u, grad_v};
    if (derivatives) {
        const auto du1 = u1 - u0, du2 = u2 - u0, dv1 = v1 - v0, dv2 = v2 - v0;
        const auto determinant = du1 * dv2 - du2 * dv1;
        $if (absolute(determinant) > 1e-9f) {
            result.dpdu = (e1 * dv2 - e2 * dv1) * (1.f / determinant);
            result.barycentric_derivatives =
                make_float4(dv2 / determinant, -dv1 / determinant, -du2 / determinant, du1 / determinant);
        } $else {
            const Frame frame{ng};
            result.dpdu = frame.tangent;
        };
    }
    return result;
}

} // namespace sowilo::dsl
