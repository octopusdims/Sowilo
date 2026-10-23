#pragma once
#include "geometry/interaction.hpp"
#include "surface/scattering.hpp"

namespace sowilo::dsl {
// The cone width is a full world-space diameter at this vertex. UV gradients
// turn its conservative tangent-plane footprint into the checker box widths.
inline Surface surface_interaction(const GeometryResources &scene, const Hit &hit, V3 wo, F cone_width,
                                   bool derivatives = false, const runes::Float *shutter = nullptr) {
    const auto data = triangle_hit_data(scene, hit, derivatives, shutter);
    const auto b1 = extract<0>(hit.barycentrics), b2 = extract<1>(hit.barycentrics);
    const auto normals = triangle_normals(scene, hit.instance_index, data.triangle, b1, b2);
    const auto ns = normals.ns;
    const auto width = cone_width / maximum(absolute(dot3(normals.ng, wo)), 1e-6f);
    Var<sowilo::Surface> result{data.position,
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
    return result.load();
}
} // namespace sowilo::dsl
