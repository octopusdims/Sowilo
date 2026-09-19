#pragma once
#include "geometry/triangle.hpp"

namespace sowilo::gpu {
struct TriangleNormals {
    Float3 ng, ns, raw_ns, n0, n1, n2;
};
inline TriangleNormals triangle_normals(const GpuScene &scene, U instance,
                                        const WorldTriangle &triangle, F b1, F b2) {
    const auto flags = scene.instance_flags->read(instance);
    const auto reverse = (flags & ReverseOrientation) != 0u;
    const auto source_orientation = (flags & SourceOrientation) != 0u;
    auto ng = triangle.normal();
    Bool flip = reverse;
    if_(source_orientation & ((flags & SwapsHandedness) != 0u), [&] { flip = !flip; });
    if_(flip, [&] { ng = -ng; });
    const auto inverse = affine(scene.inverses,instance);
    auto normal = [&](U index) {
        const auto source = scene.normals->read(index);
        Float3 n = ng;
        if_((cast<unsigned>(extract<3>(source)) & 1u) != 0u, [&] {
            n = inverse.transpose_vector(xyz(source));
            if_((flags & WeightedNormals) == 0u, [&] {
                const auto magnitude = absolute_max(n);
                n = normalized(make_float3(extract<0>(n)/magnitude, extract<1>(n)/magnitude, extract<2>(n)/magnitude));
            });
            if_(reverse, [&] { n = -n; });
        });
        return n;
    };
    const auto n0 = normal(extract<0>(triangle.indices)), n1 = normal(extract<1>(triangle.indices)),
               n2 = normal(extract<2>(triangle.indices));
    Float3 ns = scale(n0,1.f-b1-b2) + scale(n1,b1) + scale(n2,b2);
    // Preserve arbitrarily small weighted normals without a length cutoff.
    const auto magnitude = absolute_max(ns);
    if_(magnitude > 0.f, [&] {
        ns = normalized(make_float3(extract<0>(ns)/magnitude,extract<1>(ns)/magnitude,extract<2>(ns)/magnitude));
    });
    const Float3 raw_ns = ns;
    if_(dot3(ns,ns) < .5f, [&] { ns = ng; });
    if_(dot3(ns,ng) < 0.f, [&] {
        if_else(source_orientation,[&] { ng = -ng; },[&] { ns = -ns; });
    });
    return {ng,ns,raw_ns,n0,n1,n2};
}
inline Float3 geometric_normal(const GpuScene &scene, U instance,
                               const WorldTriangle &triangle, F b1, F b2) {
    const auto flags = scene.instance_flags->read(instance);
    auto ng = triangle.normal();
    if_else((flags & SourceOrientation) != 0u, [&] {
        ng = triangle_normals(scene,instance,triangle,b1,b2).ng;
    }, [&] {
        if_((flags & ReverseOrientation) != 0u,[&] { ng = -ng; });
    });
    return ng;
}
} // namespace sowilo::gpu
