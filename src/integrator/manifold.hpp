#pragma once

#include "integrator/medium_boundary.hpp"
#include "geometry/ray_offset.hpp"
#include "surface/fresnel.hpp"

namespace sowilo::gpu::manifold {

inline constexpr float angular_tolerance = 2e-6f;

struct Target { Float3 position, normal; };
struct Connection {
    Bool valid{false};
    Float3 direction = runes::float3{}, last_direction = runes::float3{};
    Float geometry{0.f}, transmission{1.f};
    UInt vertices{0u};
};

inline Bool supported(const GpuScene &scene, const GpuMaterials &materials,
                      const Hit &hit, const BsdfParameters &material) {
    const auto index = scene.instance_materials->read(hit.instance_index);
    Bool result = (materials.kinds->read(index) == 3u) &
        ((material.alpha == 0.f) | (material.eta == 1.f));
    if (has_feature(materials.features, SceneFeature::SurfaceMapping)) {
        const auto roots = materials.mapping_roots->read(index);
        result = result & (extract<1>(roots) == 0u) & (extract<3>(roots) == 0u);
    }
    if (has_feature(materials.features, SceneFeature::Cutouts))
        result = result & (extract<1>(materials.alpha_roots->read(hit.instance_index)) == 0u);
    if (has_feature(materials.features, SceneFeature::TextureGraph))
        result = result & ((extract<3>(materials.texture_roots->read(index)) == 0u) | (material.eta == 1.f));
    if (has_feature(materials.features, SceneFeature::Anisotropic)) {
        const auto roots = materials.axis_roots->read(index);
        result = result & (((extract<1>(roots) == 0u) & (extract<3>(roots) == 0u)) | (material.eta == 1.f));
    }
    return result;
}

struct DifferentialRay {
    Float3 position, direction;
    Float3 dpdu = runes::float3{}, dpdv = runes::float3{};
    Float3 dddu, dddv;
    explicit DifferentialRay(V3 p, V3 d) : position{p}, direction{d},
        dddu{Frame{d}.tangent}, dddv{Frame{d}.bitangent} {}

    // Differentiate a ray/plane intersection in world-space coordinates.
    Float3 intersect_derivative(V3 dp, V3 dd, F distance, V3 normal) const {
        const auto delta = dp + scale(dd, distance);
        return delta - scale(direction, dot3(normal, delta) / dot3(normal, direction));
    }
};

struct Walk {
    Bool valid{false};
    Float3 position = runes::float3{}, last_direction = runes::float3{};
    Float3 dpdu = runes::float3{}, dpdv = runes::float3{};
    Float transmission{1.f};
    UInt vertices{0u};
};

// Exact Snell tracing eliminates the internal manifold vertices. The two
// remaining coordinates are angular perturbations at the receiving vertex.
// Opaque visibility is evaluated separately, after Newton has converged.
template<typename Segment>
Walk walk(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
          const Target &target, V3 direction, U max_vertices, Segment &&segment) {
    Walk result;
    DifferentialRay ray{receiver.position, direction};
    Float3 origin = offset_ray_origin(receiver.position, receiver.ng, direction, receiver.position_error);
    while_([] { return Bool{true}; }, [&] {
        const auto cosine = dot3(ray.direction, target.normal);
        if_(absolute(cosine) < 1e-7f, [&] { break_(); });
        const auto end = dot3(target.position - ray.position, target.normal) / cosine;
        if_(end <= 0.f, [&] { break_(); });
        const auto trace_end = dot3(target.position - origin, target.normal) / cosine;
        const auto hit = trace_scene(scene, Ray{origin, ray.direction, Float{0.f}, next_float_down(trace_end)});
        Bool refracts = false;
        Surface surface{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}},
            Float3{runes::float3{}}, Float2{runes::float2{}}, Float{0.f}, Float{0.f}};
        Float eta = 1.f;
        if_(hit.hit, [&] {
            surface = surface_interaction(scene, hit, -ray.direction, Float{0.f});
            if (scene.has_medium_interfaces) {
                const auto boundary = scene.instance_media->read(hit.instance_index);
                if_((extract<3>(boundary) & 1u) != 0u, [&] {
                    surface.ng = boundary_normal(scene, hit);
                    if_(dot3(surface.ns, surface.ng) < 0.f, [&] { surface.ns = -surface.ns; });
                });
                if_((extract<3>(boundary) & 2u) != 0u, [&] {
                    const auto distance = dot3(surface.position - ray.position, ray.direction);
                    const auto pu = ray.intersect_derivative(ray.dpdu, ray.dddu, distance, surface.ng);
                    const auto pv = ray.intersect_derivative(ray.dpdv, ray.dddv, distance, surface.ng);
                    segment(ray.position, surface.position, ray.direction, hit, true);
                    ray.position = surface.position; ray.dpdu = pu; ray.dpdv = pv;
                    origin = offset_ray_origin(surface.position, surface.ng, ray.direction, surface.position_error);
                    continue_();
                });
            }
            auto material = material_parameters(materials,
                scene.instance_materials->read(hit.instance_index), surface);
            if (scene.has_medium_interfaces) {
                const auto boundary = scene.instance_media->read(hit.instance_index);
                if_((extract<3>(boundary) & 1u) != 0u, [&] {
                    material.eta = bitcast<float>(extract<2>(boundary));
                });
            }
            refracts = supported(scene, materials, hit, material);
            eta = material.eta;
            if_(dot3(surface.wo, surface.ng) < 0.f, [&] { eta = 1.f / eta; });
        });
        if_(!refracts, [&] {
            result.position = ray.position + scale(ray.direction, end);
            result.last_direction = ray.direction;
            result.dpdu = ray.intersect_derivative(ray.dpdu, ray.dddu, end, target.normal);
            result.dpdv = ray.intersect_derivative(ray.dpdv, ray.dddv, end, target.normal);
            result.valid = result.vertices > 0u;
            segment(ray.position, result.position, ray.direction, hit, false);
            break_();
        });
        if_(result.vertices == max_vertices, [&] { break_(); });
        const auto distance = dot3(surface.position - ray.position, ray.direction);
        const auto pu = ray.intersect_derivative(ray.dpdu, ray.dddu, distance, surface.ng);
        const auto pv = ray.intersect_derivative(ray.dpdv, ray.dddv, distance, surface.ng);
        if_(eta == 1.f, [&] {
            segment(ray.position, surface.position, ray.direction, hit, true);
            result.vertices += 1u;
            ray.position = surface.position; ray.dpdu = pu; ray.dpdv = pv;
            origin = offset_ray_origin(surface.position, surface.ng, ray.direction, surface.position_error);
            continue_();
        });
        Float3 n = surface.ns;
        if_(dot3(n, ray.direction) > 0.f, [&] { n = -n; });
        const auto ci = -dot3(n, ray.direction), mu = 1.f / eta;
        const auto ct2 = 1.f - mu * mu * (1.f - ci * ci);
        if_((ci <= 0.f) | (ct2 <= 0.f), [&] { break_(); });
        const auto ct = sqrt(ct2), q = mu * ci - ct;
        const auto next_direction = scale(ray.direction, mu) + scale(n, q);
        if_(!transmission_hemisphere(surface, next_direction), [&] { break_(); });

        const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index);
        const auto normals = triangle_normals(scene, hit.instance_index, triangle,
            extract<0>(hit.barycentrics), extract<1>(hit.barycentrics));
        const auto raw = scale(normals.n0, 1.f - extract<0>(hit.barycentrics) - extract<1>(hit.barycentrics)) +
            scale(normals.n1, extract<0>(hit.barycentrics)) + scale(normals.n2, extract<1>(hit.barycentrics));
        const auto area = cross3(triangle.e1, triangle.e2);
        const auto dual1 = scale(cross3(triangle.e2, area), 1.f / dot3(area, area));
        const auto dual2 = scale(cross3(area, triangle.e1), 1.f / dot3(area, area));
        auto refract_derivative = [&](V3 dp, V3 dd) {
            Float3 dn = runes::float3{};
            const auto magnitude = absolute_max(raw);
            if_(magnitude > 0.f, [&] {
                const auto scaled = make_float3(extract<0>(raw) / magnitude,
                    extract<1>(raw) / magnitude, extract<2>(raw) / magnitude);
                auto dm = scale(normals.n1 - normals.n0, dot3(dual1, dp)) +
                    scale(normals.n2 - normals.n0, dot3(dual2, dp));
                dm = make_float3(extract<0>(dm) / magnitude, extract<1>(dm) / magnitude, extract<2>(dm) / magnitude);
                if_(dot3(raw, n) < 0.f, [&] { dm = -dm; });
                dn = scale(dm - scale(n, dot3(n, dm)), 1.f / sqrt(dot3(scaled, scaled)));
            });
            const auto dc = -dot3(dn, ray.direction) - dot3(n, dd);
            return scale(dd, mu) + scale(n, (mu - mu * mu * ci / ct) * dc) + scale(dn, q);
        };
        const auto du = refract_derivative(pu, ray.dddu), dv = refract_derivative(pv, ray.dddv);
        segment(ray.position, surface.position, ray.direction, hit, true);
        result.transmission *= (1.f - dielectric_fresnel(ci, eta)) * mu * mu;
        result.vertices += 1u;
        ray.position = surface.position; ray.direction = normalized(next_direction);
        ray.dpdu = pu; ray.dpdv = pv; ray.dddu = du; ray.dddv = dv;
        origin = offset_ray_origin(surface.position, surface.ng, ray.direction, surface.position_error);
    });
    return result;
}

inline Connection solve(const GpuScene &scene, const GpuMaterials &materials,
                        const Surface &receiver, const Target &target, U max_vertices) {
    Connection result;
    const auto delta = target.position - receiver.position;
    const auto distance2 = dot3(delta, delta);
    const Frame endpoint_frame{target.normal};
    Float3 direction = normalized(delta), best_direction = direction, step = runes::float3{};
    Float best_error = 0x1.fffffep127f;
    for_(0u, 32u, 1u, [&](UInt iteration) {
        const auto path = walk(scene, materials, receiver, target, direction, max_vertices,
            [](V3, V3, V3, const Hit &, bool) {});
        const auto residual = path.position - target.position;
        const auto error = dot3(residual, residual);
        if_(path.valid & (error < best_error), [&] {
            const auto a = dot3(endpoint_frame.tangent, path.dpdu), b = dot3(endpoint_frame.tangent, path.dpdv);
            const auto c = dot3(endpoint_frame.bitangent, path.dpdu), d = dot3(endpoint_frame.bitangent, path.dpdv);
            const auto determinant = a * d - b * c;
            if_((determinant == 0.f) | !isfinite(determinant), [&] { break_(); });
            const auto x = dot3(endpoint_frame.tangent, residual), y = dot3(endpoint_frame.bitangent, residual);
            const auto du = (b * y - d * x) / determinant, dv = (c * x - a * y) / determinant;
            if_((error <= 1e-10f * distance2) & (du * du + dv * dv <= angular_tolerance * angular_tolerance), [&] {
                result.valid = true; result.direction = direction; result.last_direction = path.last_direction;
                result.geometry = 1.f / absolute(determinant); result.transmission = path.transmission;
                result.vertices = path.vertices;
                break_();
            });
            best_direction = direction; best_error = error;
            const Frame frame{direction};
            step = scale(frame.tangent, du) + scale(frame.bitangent, dv);
            direction = normalized(best_direction + step);
            continue_();
        });
        if_(iteration == 0u, [&] { break_(); });
        step = scale(step, .5f);
        direction = normalized(best_direction + step);
    });
    return result;
}

} // namespace sowilo::gpu::manifold
