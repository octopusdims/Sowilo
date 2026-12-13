#pragma once
#include "core/shader.hpp"
#include "geometry/triangle.hpp"

namespace sowilo::dsl {
struct TriangleNormals {
    Float3 ng, ns, raw_ns, n0, n1, n2;
};
inline TriangleNormals triangle_normals(const GeometryResources &scene, UInt instance, const WorldTriangle &triangle,
                                        Float b1, Float b2) {
    const auto flags = scene.instance_flags->read(instance);
    const auto reverse = (flags & ReverseOrientation) != 0u;
    const auto source_orientation = (flags & SourceOrientation) != 0u;
    Var ng = triangle.normal();
    Var<bool> flip = reverse;
    $if (all(source_orientation, (flags & SwapsHandedness) != 0u)) {
        flip = !flip;
    };
    $if (flip) {
        ng = -ng;
    };
    const auto inverse = affine(scene.inverses, instance);
    auto normal = [&](UInt index) {
        const auto source = scene.normals->read(index);
        Var n = def(ng);
        $if ((cast<unsigned>(source.w) & authored_normal_bit) != 0u) {
            n = inverse.transpose_vector(xyz(source));
            $if ((flags & WeightedNormals) == 0u) {
                const auto magnitude = absolute_max(n);
                n = normalized(make_float3(n.x / magnitude, n.y / magnitude, n.z / magnitude));
            };
            $if (reverse) {
                n = -n;
            };
        };
        return def(n);
    };
    const auto n0 = normal(triangle.indices.x), n1 = normal(triangle.indices.y), n2 = normal(triangle.indices.z);
    Var ns = n0 * (1.f - b1 - b2) + n1 * b1 + n2 * b2;
    // Preserve arbitrarily small weighted normals without a length cutoff.
    const auto magnitude = absolute_max(ns);
    $if (magnitude > 0.f) {
        ns = normalized(make_float3(ns.x / magnitude, ns.y / magnitude, ns.z / magnitude));
    };
    const Float3 raw_ns = ns;
    $if (dot3(ns, ns) < .5f) {
        ns = ng;
    };
    $if (dot3(ns, ng) < 0.f) {
        $if (source_orientation) {
            ng = -ng;
        } $else {
            ns = -ns;
        };
    };
    return {ng, ns, raw_ns, n0, n1, n2};
}
inline Float3 geometric_normal(const GeometryResources &scene, UInt instance, const WorldTriangle &triangle, Float b1,
                               Float b2) {
    const auto flags = scene.instance_flags->read(instance);
    Var ng = triangle.normal();
    $if ((flags & SourceOrientation) != 0u) {
        ng = triangle_normals(scene, instance, triangle, b1, b2).ng;
    } $else {
        $if ((flags & ReverseOrientation) != 0u) {
            ng = -ng;
        };
    };
    return ng;
}
} // namespace sowilo::dsl
