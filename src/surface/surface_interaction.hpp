#pragma once
#include "geometry/interaction.hpp"
#include "surface/scattering.hpp"
#include "surface/curve_geometry.hpp"

namespace sowilo::dsl {
// The cone width is a full world-space diameter at this vertex. UV gradients
// turn its conservative tangent-plane footprint into the checker box widths.
inline Surface triangle_surface(const GeometryResources &scene, const Hit &hit, V3 wo, F cone_width,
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
        result.uv_du = data.dpdu.load();
        result.uv_dv = scale(data.triangle.e1, extract<2>(d)) + scale(data.triangle.e2, extract<3>(d));
        if_(dot3(result.uv_dv, result.uv_dv) == 0.f, [&] {
            result.uv_du = result.dpdu.load();
            result.uv_dv = result.dpdv.load();
        });
        result.object_x = xyz(data.triangle.transform.x);
        result.object_y = xyz(data.triangle.transform.y);
        result.object_z = xyz(data.triangle.transform.z);
        const auto interpolated = normals.n0 + scale(normals.n1 - normals.n0, b1) +
                                  scale(normals.n2 - normals.n0, b2);
        result.normal_interpolation_length = maximum(sqrt(dot3(interpolated, interpolated)), 1e-20f);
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

inline Bool hit_native_curve(const GeometryResources &scene, const Hit &hit) {
    if (scene.curve_spans.empty()) return Bool{false};
    return (scene.instance_flags->read(hit.instance_index) & NativeCurves) != 0u;
}

inline Surface curve_surface(const GeometryResources &scene, const Hit &hit, const Ray &ray, F cone_width,
                             const runes::Float *shutter) {
    const auto first = scene.curve_spans->read(scene.instance_curve_offsets->read(hit.instance_index) +
                                               hit.primitive_index);
    const std::array controls{scene.curve_controls->read(first), scene.curve_controls->read(first + 1u),
                              scene.curve_controls->read(first + 2u), scene.curve_controls->read(first + 3u)};
    const auto u = clamp(extract<0>(hit.barycentrics), 0.f, 1.f);
    const auto curve = bspline_geometry(controls, u);
    const auto center = xyz(curve.value), velocity = xyz(curve.derivative);
    const auto position = ray.origin + scale(ray.direction, hit.t);
    const auto transform = affine(scene.transforms, hit.instance_index);
    const auto inverse = affine(scene.inverses, hit.instance_index);
    Var<runes::float3> moving_offset = runes::float3{};
    if (shutter && !scene.velocities.empty())
        moving_offset.store(scale(scene.velocities->read(hit.instance_index), *shutter));
    const auto object_hit = inverse.point(position - moving_offset.load());
    const auto normal0 = scene.curve_normals->read(first);
    Var<runes::float3> normal = round_curve_normal(curve, object_hit), tangent = velocity;
    if_(extract<3>(normal0) != 0.f, [&] {
        const std::array normals{normal0, scene.curve_normals->read(first + 1u),
                                 scene.curve_normals->read(first + 2u), scene.curve_normals->read(first + 3u)};
        const auto ribbon = ribbon_geometry(controls, normals, u);
        tangent.store(velocity + scale(ribbon.derivative, 2.f * extract<1>(hit.barycentrics) - 1.f));
        normal.store(cross3(tangent.load(), ribbon.width));
    });
    const auto wo = -ray.direction;
    Var<runes::float3> ng = inverse.transpose_vector(normal.load());
    if_else(dot3(ng.load(), ng.load()) > 1e-30f, [&] { ng.store(normalized(ng.load())); },
            [&] { ng.store(normalized(wo)); });
    if_((scene.instance_flags->read(hit.instance_index) & ReverseOrientation) != 0u,
        [&] { ng.store(-ng.load()); });
    const auto world_tangent = transform.vector(tangent.load());
    const auto radius = extract<3>(curve.value);
    const auto width = cone_width / maximum(absolute(dot3(ng.load(), wo)), 1e-6f);
    const auto scale_bound = absolute_max(transform.abs_vector(splat(1.f)));
    const auto error = scale(abs3(ray.origin) + abs3(scale(ray.direction, hit.t)) +
                                 transform.abs_vector(abs3(center) + splat(radius)), gamma(12));
    Var<sowilo::Surface> surface{position, ng.load(), ng.load(), wo, hit.barycentrics,
                                 width / maximum(sqrt(dot3(world_tangent, world_tangent)), 1e-8f),
                                 width / maximum(2.f * radius * scale_bound, 1e-8f), error,
                                 scene.traversal_error->read(hit.instance_index), ng.load()};
    surface.dpdv.store(cross3(ng.load(), world_tangent));
    surface.dpdu.store(cross3(surface.dpdv.load(), ng.load()));
    if_(dot3(surface.dpdu.load(), surface.dpdu.load()) < 1e-20f, [&] {
        const Frame frame{ng.load()};
        surface.dpdu.store(frame.tangent.load());
        surface.dpdv.store(frame.bitangent.load());
    });
    surface.uv_du = surface.dpdu.load();
    surface.uv_dv = surface.dpdv.load();
    surface.object_x = xyz(transform.x);
    surface.object_y = xyz(transform.y);
    surface.object_z = xyz(transform.z);
    surface.normal_interpolation_length = 1.f;
    return surface.load();
}

inline Surface surface_interaction(const GeometryResources &scene, const Hit &hit, const Ray &ray, F cone_width,
                                   bool derivatives = false, const runes::Float *shutter = nullptr) {
    if (scene.curve_spans.empty()) return triangle_surface(scene, hit, -ray.direction, cone_width, derivatives, shutter);
    if (!scene.triangle_count) return curve_surface(scene, hit, ray, cone_width, shutter);
    Var<sowilo::Surface> result;
    if_else(hit_native_curve(scene, hit), [&] { result.store(curve_surface(scene, hit, ray, cone_width, shutter)); },
            [&] { result.store(triangle_surface(scene, hit, -ray.direction, cone_width, derivatives, shutter)); });
    return result.load();
}
} // namespace sowilo::dsl
