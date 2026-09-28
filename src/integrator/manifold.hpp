#pragma once
#include <limits>

#include "integrator/manifold_chain.hpp"
#include "integrator/manifold_differential.hpp"
#include "surface/fresnel.hpp"

namespace sowilo::gpu::manifold {

inline constexpr float angular_tolerance = 2e-6f;
inline constexpr float root_tolerance = 1e-4f;

struct Target {
    Float3 position, normal;
};
struct Connection {
    Bool valid{false};
    Bool reversed{false};
    Float3 direction = runes::float3{}, last_direction = runes::float3{};
    Float geometry{0.f};
    Float3 weight = runes::float3{1, 1, 1};
    UInt vertices{0u};
    Chain chain;
};

struct DifferentialRay {
    Float3 position, direction;
    Float3 dpdu = runes::float3{}, dpdv = runes::float3{};
    Float3 dddu, dddv;
    explicit DifferentialRay(V3 p, V3 d)
        : position{p}, direction{d}, dddu{Frame{d}.tangent}, dddv{Frame{d}.bitangent} {}

    Float3 intersect_derivative(V3 dp, V3 dd, F distance, V3 normal) const {
        const auto delta = dp + scale(dd, distance);
        return delta - scale(direction, dot3(normal, delta) / dot3(normal, direction));
    }
};

struct Walk {
    Bool valid{false};
    Float3 position = runes::float3{}, last_direction = runes::float3{};
    Float3 dpdu = runes::float3{}, dpdv = runes::float3{};
    Float3 weight = runes::float3{1, 1, 1};
    UInt vertices{0u};
};

// Eliminate internal vertices by exact reflection/refraction. Projection
// follows a fixed instance/event sequence, including across triangle seams;
// only the final segment is intersected with the emitter plane.
template <typename Segment>
Walk walk(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver, const Target &target,
          V3 direction, const Chain &chain, Segment &&segment) {
    Walk result;
    DifferentialRay ray{receiver.position, direction};
    Float3 origin = offset_ray_origin(receiver.position, receiver.ng, direction, receiver.position_error);
    while_([&] { return chain.valid & (result.vertices < chain.count); },
           [&] {
               const auto hit = trace_scene(scene, Ray{origin, ray.direction, Float{0.f}, Float{ray_max}});
               if_(!hit.hit, [&] { break_(); });
               const auto vertex = interaction(scene, materials, hit, ray.direction);
               const auto &surface = vertex.surface;
               if_(!vertex.null_boundary & !matches(chain, result.vertices, hit.instance_index, vertex.event), [&] {
                   // Visibility is independent of projection. An unrelated obstacle
                   // must not prevent Newton from reaching its intended caster.
                   origin = offset_ray_origin(surface.position, surface.ng, ray.direction, surface.position_error);
                   continue_();
               });
               if_(!vertex.null_boundary & !vertex.supported, [&] { break_(); });
               const auto distance = dot3(surface.position - ray.position, ray.direction);
               const auto pu = ray.intersect_derivative(ray.dpdu, ray.dddu, distance, surface.ng);
               const auto pv = ray.intersect_derivative(ray.dpdv, ray.dddv, distance, surface.ng);
               if_(vertex.null_boundary, [&] {
                   segment(ray.position, surface.position, ray.direction, hit, true);
                   ray.position = surface.position;
                   ray.dpdu = pu;
                   ray.dpdv = pv;
                   origin = offset_ray_origin(surface.position, surface.ng, ray.direction, surface.position_error);
                   continue_();
               });

               const auto scattered = sample_smooth(vertex);
               if_(!accepted_event(vertex.event, scattered), [&] { break_(); });

               Float3 n = surface.ns;
               if_(dot3(n, ray.direction) > 0.f, [&] { n = -n; });
               const SmoothNormalDifferential normal{scene, hit, n};
               const auto nu = normal.evaluate(pu), nv = normal.evaluate(pv);
               const auto ci = clamp(-dot3(n, ray.direction), 0.f, 1.f);
               Float3 du = ray.dddu, dv = ray.dddv;
               if_else(
                   vertex.event == static_cast<unsigned>(Event::Reflection),
                   [&] {
                       du = reflect_derivative(ray.direction, ray.dddu, n, nu);
                       dv = reflect_derivative(ray.direction, ray.dddv, n, nv);
                   },
                   [&] {
                       if_(vertex.eta != 1.f, [&] {
                           const auto mu = 1.f / vertex.eta;
                           const auto ct = sqrt(1.f - maximum(1.f - ci * ci, 0.f) / (vertex.eta * vertex.eta));
                           const auto q = ci / vertex.eta - ct;
                           auto derivative = [&](V3 dd, V3 dn) {
                               const auto dc = -dot3(dn, ray.direction) - dot3(n, dd);
                               return scale(dd, mu) + scale(n, (mu - mu * mu * ci / ct) * dc) + scale(dn, q);
                           };
                           du = derivative(ray.dddu, nu);
                           dv = derivative(ray.dddv, nv);
                       });
                   });
               segment(ray.position, surface.position, ray.direction, hit, true);
               result.vertices += 1u;
               result.weight *= scale(scattered.weight, scattered.pdf.value);
               ray.position = surface.position;
               ray.direction = normalized(scattered.wi);
               ray.dpdu = pu;
               ray.dpdv = pv;
               ray.dddu = du;
               ray.dddv = dv;
               origin = offset_ray_origin(surface.position, surface.ng, ray.direction, surface.position_error);
           });
    if_(chain.valid & (chain.count > 0u) & (result.vertices == chain.count), [&] {
        const auto cosine = dot3(ray.direction, target.normal);
        if_(absolute(cosine) > 1e-7f, [&] {
            const auto end = dot3(target.position - origin, target.normal) / cosine;
            if_(end > 0.f, [&] {
                result.position = origin + scale(ray.direction, end);
                result.last_direction = ray.direction;
                const auto distance = dot3(result.position - ray.position, ray.direction);
                result.dpdu = ray.intersect_derivative(ray.dpdu, ray.dddu, distance, target.normal);
                result.dpdv = ray.intersect_derivative(ray.dpdv, ray.dddv, distance, target.normal);
                result.valid = true;
                const Hit endpoint{Bool{false}, Float{end}, UInt{~0u}, UInt{~0u}, Float2{runes::float2{}}};
                segment(ray.position, result.position, ray.direction, endpoint, false);
            });
        });
    });
    return result;
}

template <typename Segment>
Walk walk(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver, const Target &target,
          V3 direction, U max_vertices, Segment &&segment) {
    Chain chain;
    trace_chain(scene, materials, receiver, direction, max_vertices, chain);
    return walk(scene, materials, receiver, target, direction, chain, std::forward<Segment>(segment));
}

inline Connection solve(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                        const Target &target, const Chain &chain, V3 seed) {
    Connection result;
    result.chain = chain;
    const auto delta = target.position - receiver.position;
    const auto distance2 = dot3(delta, delta);
    const Frame endpoint_frame{target.normal};
    Float3 direction = normalized(seed), best_direction = direction, step = runes::float3{};
    Float best_error = std::numeric_limits<float>::max();
    if_(result.chain.valid, [&] {
        for_(0u, 32u, 1u, [&](UInt iteration) {
            const auto path =
                walk(scene, materials, receiver, target, direction, result.chain, [](V3, V3, V3, const Hit &, bool) {});
            const auto residual = path.position - target.position;
            const auto error = dot3(residual, residual);
            if_(path.valid & (error < best_error), [&] {
                const auto a = dot3(endpoint_frame.tangent, path.dpdu), b = dot3(endpoint_frame.tangent, path.dpdv);
                const auto c = dot3(endpoint_frame.bitangent, path.dpdu), d = dot3(endpoint_frame.bitangent, path.dpdv);
                const auto scale_j = maximum(maximum(absolute(a), absolute(b)), maximum(absolute(c), absolute(d)));
                if_(!(scale_j > 0.f) | !isfinite(scale_j), [&] { break_(); });
                const auto an = a / scale_j, bn = b / scale_j, cn = c / scale_j, dn = d / scale_j;
                const auto determinant = an * dn - bn * cn;
                if_((determinant == 0.f) | !isfinite(determinant), [&] { break_(); });
                const auto x = dot3(endpoint_frame.tangent, residual) / scale_j,
                           y = dot3(endpoint_frame.bitangent, residual) / scale_j;
                const auto du = (bn * y - dn * x) / determinant, dv = (cn * x - an * y) / determinant;
                // Near critical angles J amplifies the rounding of a unit ray.
                // Keep angular convergence and allow for amplified roundoff;
                // this small FP32 allowance is not a universal error bound.
                const auto norm_j = scale_j * sqrt(an * an + bn * bn + cn * cn + dn * dn);
                const auto tolerance = 1e-5f * sqrt(distance2) + 0x1p-21f * norm_j;
                if_((error <= tolerance * tolerance) & (du * du + dv * dv <= angular_tolerance * angular_tolerance),
                    [&] {
                        result.geometry = (1.f / (scale_j * absolute(determinant))) / scale_j;
                        result.valid = (result.geometry > 0.f) & isfinite(result.geometry) & finite3(path.weight);
                        result.reversed = determinant < 0.f;
                        result.direction = direction;
                        result.last_direction = path.last_direction;
                        result.weight = path.weight;
                        result.vertices = path.vertices;
                        break_();
                    });
                best_direction = direction;
                best_error = error;
                const Frame frame{direction};
                step = scale(frame.tangent, du) + scale(frame.bitangent, dv);
                direction = normalized(best_direction + step);
                continue_();
            });
            if_(iteration == 0u, [&] { break_(); });
            step = scale(step, .5f);
            direction = normalized(best_direction + step);
        });
    });
    return result;
}

inline Connection solve(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                        const Target &target, U max_vertices, V3 seed) {
    Chain chain;
    trace_chain(scene, materials, receiver, seed, max_vertices, chain);
    return solve(scene, materials, receiver, target, chain, seed);
}

inline Connection solve(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                        const Target &target, U max_vertices) {
    return solve(scene, materials, receiver, target, max_vertices, normalized(target.position - receiver.position));
}

inline Bool same_root(const Connection &a, const Chain &chain, V3 direction, const Bool &reversed) {
    const auto difference = a.direction - direction;
    return a.valid & (a.reversed == reversed) & same_chain(a.chain, chain) &
           (dot3(difference, difference) < root_tolerance * root_tolerance);
}

} // namespace sowilo::gpu::manifold
