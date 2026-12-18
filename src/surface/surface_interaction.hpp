#pragma once
#include "core/shader.hpp"
#include "geometry/interaction.hpp"
#include "surface/scattering.hpp"
#include "surface/curve_geometry.hpp"

namespace sowilo::dsl {
struct UvFootprint {
    Float u, v;
    Float3 metric;
};

// Project a circular ray cross-section onto the geometric tangent plane.
// Each UV gradient gains a component along the plane normal. Their Gram
// matrix preserves the in-plane angle and the shearing of the UV mapping.
inline UvFootprint projected_uv_footprint(Float3 gu, Float3 gv, Float3 ng, Float3 wo, Float diameter) {
    const auto scale = diameter / max(abs(dot(ng, wo)), 1e-6f);
    const auto u = dot(gu, wo) * scale, v = dot(gv, wo) * scale;
    const auto du = gu * diameter, dv = gv * diameter;
    return {scale * length(gu), scale * length(gv),
            make_float3(dot(du, du) + u * u, dot(du, dv) + u * v, dot(dv, dv) + v * v)};
}

// The cone width is a full world-space diameter at this vertex. UV gradients
// turn its conservative tangent-plane footprint into the checker box widths.
inline Surface triangle_surface(const GeometryResources &scene, const Hit &hit, Float3 wo, Float cone_width,
                                bool derivatives = false, const runes::Float *shutter = nullptr) {
    const auto data = triangle_hit_data(scene, hit, derivatives, shutter);
    const auto b1 = hit.barycentrics.x, b2 = hit.barycentrics.y;
    const auto normals = triangle_normals(scene, hit.instance_index, data.triangle, b1, b2);
    const auto ns = normals.ns;
    const auto footprint = projected_uv_footprint(data.grad_u, data.grad_v, normals.ng, wo, cone_width);
    Var<sowilo::Surface> result{data.position,
                                normals.ng,
                                ns,
                                wo,
                                data.uv,
                                footprint.u,
                                footprint.v,
                                triangle_position_error(scene, hit.instance_index, data.triangle, data.position),
                                scene.traversal_error->read(hit.instance_index),
                                normals.raw_ns};
    result.uv_metric = footprint.metric;
    if (derivatives) {
        // Source normal maps use an orthogonal, right-handed shading frame.
        result.dpdv = cross(ns, data.dpdu);
        result.dpdu = cross(result.dpdv, ns);
        $if (dot(result.dpdu, result.dpdu) < 1e-20f) {
            const Frame frame{ns};
            result.dpdu = frame.tangent;
            result.dpdv = frame.bitangent;
        };
        const Float4 d = data.barycentric_derivatives;
        result.uv_du = data.dpdu;
        result.uv_dv = data.triangle.e1 * d.z + data.triangle.e2 * d.w;
        $if (dot(result.uv_dv, result.uv_dv) == 0.f) {
            result.uv_du = result.dpdu;
            result.uv_dv = result.dpdv;
        };
        result.object_x = data.triangle.transform.x.xyz();
        result.object_y = data.triangle.transform.y.xyz();
        result.object_z = data.triangle.transform.z.xyz();
        const auto interpolated = normals.n0 + (normals.n1 - normals.n0) * b1 + (normals.n2 - normals.n0) * b2;
        result.normal_interpolation_length = max(length(interpolated), 1e-20f);
        result.dndu = (normals.n1 - normals.n0) * d.x + (normals.n2 - normals.n0) * d.y;
        result.dndv = (normals.n1 - normals.n0) * d.z + (normals.n2 - normals.n0) * d.w;
        $if (dot(normals.raw_ns, ns) < 0.f) {
            result.dndu = -result.dndu;
            result.dndv = -result.dndv;
        };
    }
    return result;
}

inline Bool hit_native_curve(const GeometryResources &scene, const Hit &hit) {
    if (scene.curve_spans.empty()) return false;
    return (scene.instance_flags->read(hit.instance_index) & NativeCurves) != 0u;
}

inline Surface curve_surface(const GeometryResources &scene, const Hit &hit, const Ray &ray, Float cone_width,
                             const runes::Float *shutter) {
    const auto first =
        scene.curve_spans->read(scene.instance_curve_offsets->read(hit.instance_index) + hit.primitive_index);
    const std::array controls{scene.curve_controls->read(first), scene.curve_controls->read(first + 1u),
                              scene.curve_controls->read(first + 2u), scene.curve_controls->read(first + 3u)};
    const auto u = clamp(hit.barycentrics.x, 0.f, 1.f);
    const auto curve = bspline_geometry(controls, u);
    const auto center = curve.value.xyz(), velocity = curve.derivative.xyz();
    const auto position = ray.origin + ray.direction * hit.t;
    const auto transform = affine(scene.transforms, hit.instance_index);
    const auto inverse = affine(scene.inverses, hit.instance_index);
    Var moving_offset = runes::float3{};
    if (shutter && !scene.velocities.empty()) moving_offset = scene.velocities->read(hit.instance_index) * *shutter;
    const auto object_hit = inverse.point(position - moving_offset);
    const auto normal0 = scene.curve_normals->read(first);
    Var normal = round_curve_normal(curve, object_hit), tangent = velocity;
    $if (normal0.w != 0.f) {
        const std::array normals{normal0, scene.curve_normals->read(first + 1u), scene.curve_normals->read(first + 2u),
                                 scene.curve_normals->read(first + 3u)};
        const auto ribbon = ribbon_geometry(controls, normals, u);
        tangent = velocity + ribbon.derivative * (2.f * hit.barycentrics.y - 1.f);
        normal = cross(tangent, ribbon.width);
    };
    const auto wo = -ray.direction;
    Var ng = inverse.transpose_vector(normal);
    $if (dot(ng, ng) > 1e-30f) {
        ng = normalize_safe(ng, 1e-30f);
    } $else {
        ng = normalize_safe(wo, 1e-30f);
    };
    $if ((scene.instance_flags->read(hit.instance_index) & ReverseOrientation) != 0u) {
        ng = -ng;
    };
    const auto world_tangent = transform.vector(tangent);
    const auto radius = curve.value.w;
    const auto width = cone_width / max(abs(dot(ng, wo)), 1e-6f);
    const auto scale_bound = absolute_max(transform.abs_vector(Float3{1.f}));
    const auto error =
        (abs(ray.origin) + abs(ray.direction * hit.t) + transform.abs_vector(abs(center) + radius)) * gamma(12);
    Var<sowilo::Surface> surface{position,
                                 ng,
                                 ng,
                                 wo,
                                 hit.barycentrics,
                                 width / max(length(world_tangent), 1e-8f),
                                 width / max(2.f * radius * scale_bound, 1e-8f),
                                 error,
                                 scene.traversal_error->read(hit.instance_index),
                                 ng};
    surface.dpdv = cross(ng, world_tangent);
    surface.dpdu = cross(surface.dpdv, ng);
    $if (dot(surface.dpdu, surface.dpdu) < 1e-20f) {
        const Frame frame{ng};
        surface.dpdu = frame.tangent;
        surface.dpdv = frame.bitangent;
    };
    surface.uv_du = surface.dpdu;
    surface.uv_dv = surface.dpdv;
    surface.object_x = transform.x.xyz();
    surface.object_y = transform.y.xyz();
    surface.object_z = transform.z.xyz();
    surface.normal_interpolation_length = 1.f;
    return surface;
}

inline Surface surface_interaction(const GeometryResources &scene, const Hit &hit, const Ray &ray, Float cone_width,
                                   bool derivatives = false, const runes::Float *shutter = nullptr) {
    if (scene.curve_spans.empty())
        return triangle_surface(scene, hit, -ray.direction, cone_width, derivatives, shutter);
    if (!scene.triangle_count) return curve_surface(scene, hit, ray, cone_width, shutter);
    Var<sowilo::Surface> result;
    $if (hit_native_curve(scene, hit)) {
        result = curve_surface(scene, hit, ray, cone_width, shutter);
    } $else {
        result = triangle_surface(scene, hit, -ray.direction, cone_width, derivatives, shutter);
    };
    return result;
}
} // namespace sowilo::dsl
