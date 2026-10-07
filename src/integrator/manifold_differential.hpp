#pragma once

#include "geometry/normals.hpp"

namespace sowilo::gpu::manifold {

struct SmoothNormalDifferential {
    Var<runes::float3> grad_u, grad_v;
    Var<runes::float3> dn_du = runes::float3{}, dn_dv = runes::float3{};

    SmoothNormalDifferential(const GpuScene &scene, const Hit &hit, V3 oriented_normal)
        : grad_u{runes::float3{}}, grad_v{runes::float3{}} {
        const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index);
        const auto area = cross3(triangle.e1, triangle.e2);
        const auto area_squared = dot3(area, area);
        grad_u.store(scale(cross3(triangle.e2, area), 1.f / area_squared));
        grad_v.store(scale(cross3(area, triangle.e1), 1.f / area_squared));

        const auto u = extract<0>(hit.barycentrics), v = extract<1>(hit.barycentrics);
        const auto normals = triangle_normals(scene, hit.instance_index, triangle, u, v);
        const auto normal_scale =
            maximum(absolute_max(normals.n0), maximum(absolute_max(normals.n1), absolute_max(normals.n2)));
        auto divide = [](V3 value, F divisor) {
            return make_float3(extract<0>(value) / divisor, extract<1>(value) / divisor, extract<2>(value) / divisor);
        };
        if_(normal_scale > 0.f, [&] {
            // Scale before interpolation and subtraction: weighted normals may span FP32.
            const auto n0 = divide(normals.n0, normal_scale), n1 = divide(normals.n1, normal_scale),
                       n2 = divide(normals.n2, normal_scale);
            const auto raw = scale(n0, 1.f - u - v) + scale(n1, u) + scale(n2, v);
            const auto magnitude = absolute_max(raw);
            // A vanishing interpolant uses the constant geometric fallback normal.
            if_(magnitude > 0.f, [&] {
                const auto scaled = divide(raw, magnitude);
                Var<float> inv_length = 1.f / sqrt(dot3(scaled, scaled));
                if_(dot3(scaled, oriented_normal) < 0.f, [&] { inv_length.store(-inv_length.load()); });
                auto derivative = [&](V3 delta) {
                    const auto tangent = delta - scale(oriented_normal, dot3(oriented_normal, delta));
                    return scale(divide(tangent, magnitude), inv_length.load());
                };
                dn_du.store(derivative(n1 - n0));
                dn_dv.store(derivative(n2 - n0));
            });
        });
    }

    Float3 evaluate(V3 dp) const {
        return scale(dn_du.load(), dot3(grad_u.load(), dp)) + scale(dn_dv.load(), dot3(grad_v.load(), dp));
    }
};

inline Float3 reflect_derivative(V3 direction, V3 dd, V3 normal, V3 dn) {
    const auto ci = -dot3(direction, normal);
    const auto dci = -dot3(dd, normal) - dot3(direction, dn);
    return dd + scale(normal, 2.f * dci) + scale(dn, 2.f * ci);
}

} // namespace sowilo::gpu::manifold
