#pragma once
#include "geometry/triangle.hpp"

namespace sowilo::gpu {
struct TriangleNormals {
    Float3 ng, ns, raw_ns, n0, n1, n2;
};
inline TriangleNormals triangle_normals(const GeometryResources &scene, U instance, const WorldTriangle &triangle, F b1, F b2) {
    const auto flags = scene.instance_flags->read(instance);
    const auto reverse = (flags & ReverseOrientation) != 0u;
    const auto source_orientation = (flags & SourceOrientation) != 0u;
    Var<runes::float3> ng = triangle.normal();
    Var<bool> flip = reverse;
    if_(source_orientation & ((flags & SwapsHandedness) != 0u), [&] { flip.store(!flip.load()); });
    if_(flip.load(), [&] { ng.store(-ng.load()); });
    const auto inverse = affine(scene.inverses, instance);
    auto normal = [&](U index) {
        const auto source = scene.normals->read(index);
        Var<runes::float3> n = ng.load();
        if_((cast<unsigned>(extract<3>(source)) & authored_normal_bit) != 0u, [&] {
            n.store(inverse.transpose_vector(xyz(source)));
            if_((flags & WeightedNormals) == 0u, [&] {
                const auto magnitude = absolute_max(n.load());
                n.store(normalized(make_float3(extract<0>(n.load()) / magnitude, extract<1>(n.load()) / magnitude,
                                               extract<2>(n.load()) / magnitude)));
            });
            if_(reverse, [&] { n.store(-n.load()); });
        });
        return n.load();
    };
    const auto n0 = normal(extract<0>(triangle.indices)), n1 = normal(extract<1>(triangle.indices)),
               n2 = normal(extract<2>(triangle.indices));
    Var<runes::float3> ns = scale(n0, 1.f - b1 - b2) + scale(n1, b1) + scale(n2, b2);
    // Preserve arbitrarily small weighted normals without a length cutoff.
    const auto magnitude = absolute_max(ns.load());
    if_(magnitude > 0.f, [&] {
        ns.store(normalized(make_float3(extract<0>(ns.load()) / magnitude, extract<1>(ns.load()) / magnitude,
                                        extract<2>(ns.load()) / magnitude)));
    });
    const Float3 raw_ns = ns.load();
    if_(dot3(ns.load(), ns.load()) < .5f, [&] { ns.store(ng.load()); });
    if_(dot3(ns.load(), ng.load()) < 0.f,
        [&] { if_else(source_orientation, [&] { ng.store(-ng.load()); }, [&] { ns.store(-ns.load()); }); });
    return {ng.load(), ns.load(), raw_ns, n0, n1, n2};
}
inline Float3 geometric_normal(const GeometryResources &scene, U instance, const WorldTriangle &triangle, F b1, F b2) {
    const auto flags = scene.instance_flags->read(instance);
    Var<runes::float3> ng = triangle.normal();
    if_else((flags & SourceOrientation) != 0u,
            [&] { ng.store(triangle_normals(scene, instance, triangle, b1, b2).ng); },
            [&] { if_((flags & ReverseOrientation) != 0u, [&] { ng.store(-ng.load()); }); });
    return ng.load();
}
} // namespace sowilo::gpu
