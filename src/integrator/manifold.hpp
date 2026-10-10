#pragma once
#include <limits>

#include "integrator/manifold_chain.hpp"
#include "integrator/manifold_differential.hpp"
#include "integrator/cone_differential.hpp"
#include "surface/fresnel.hpp"

namespace sowilo::gpu::manifold {

inline constexpr float angular_tolerance = 2e-6f;
inline constexpr float root_tolerance = 1e-4f;

enum class SolveFailure : unsigned { None, Seed, Projection, Singular, Arithmetic, IterationLimit };

struct Target {
    Float3 position, normal;
    Bool directional{false};
};
struct Connection {
    Var<bool> valid{false};
    Var<std::uint32_t> failure{static_cast<unsigned>(SolveFailure::Seed)};
    Var<bool> reversed{false};
    Var<runes::float3> direction = runes::float3{}, last_direction = runes::float3{};
    Var<float> geometry{0.f};
    Var<runes::float3> weight = runes::float3{1, 1, 1};
    Var<std::uint32_t> vertices{0u};
    Chain chain;
    void store(const Connection &other) {
        valid.store(other.valid.load());
        failure.store(other.failure.load());
        reversed.store(other.reversed.load());
        direction.store(other.direction.load());
        last_direction.store(other.last_direction.load());
        geometry.store(other.geometry.load());
        weight.store(other.weight.load());
        vertices.store(other.vertices.load());
        chain.store(other.chain);
    }
};

struct DifferentialRay {
    Var<runes::float3> position, direction;
    Var<runes::float3> dpdu = runes::float3{}, dpdv = runes::float3{};
    Var<runes::float3> dddu, dddv;
    explicit DifferentialRay(V3 p, V3 d)
        : position{p}, direction{d}, dddu{Frame{d}.tangent.load()}, dddv{Frame{d}.bitangent.load()} {}

    Float3 intersect_derivative(V3 dp, V3 dd, F distance, V3 normal) const {
        const auto delta = dp + scale(dd, distance);
        return delta - scale(direction.load(), dot3(normal, delta) / dot3(normal, direction.load()));
    }
};

struct Walk {
    Var<bool> valid{false};
    Var<runes::float3> position = runes::float3{}, last_direction = runes::float3{};
    Var<runes::float3> dpdu = runes::float3{}, dpdv = runes::float3{};
    Var<runes::float3> weight = runes::float3{1, 1, 1};
    Var<std::uint32_t> vertices{0u};
};

// Eliminate internal vertices by exact reflection/refraction. Projection
// follows a fixed instance/event sequence, including across triangle seams;
// only the final segment is intersected with the emitter plane.
template <bool Differential = true, typename Segment>
Walk walk(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver, const Target &target,
          V3 direction, const Chain &chain, Segment &&segment) {
    Walk result;
    DifferentialRay ray{receiver.position.load(), direction};
    Var<float> width = receiver.manifold_width.load(), spread = receiver.manifold_spread.load();
    Var<runes::float2> d_width = runes::float2{}, d_spread = runes::float2{};
    Var<runes::float3> origin =
        offset_ray_origin(receiver.position.load(), receiver.ng.load(), direction, receiver.position_error.load());
    Var<runes::float3> cone_origin = origin.load();
    while_([&] { return chain.valid.load() & (result.vertices.load() < chain.count.load()); },
           [&] {
               const auto hit =
                   trace_scene(scene, Ray{origin.load(), ray.direction.load(), Float{0.f}, Float{ray_max}});
               if_(!hit.hit, [&] { break_(); });
               Var<float> incoming_width = 0.f, cone_distance = 0.f;
               if (chain.mapped) {
                   // Match ordinary PT's distance from the offset ray origin.
                   // Projection can step past unrelated geometry; keep the cone
                   // anchored at the last actual scattering/null event in that case.
                   cone_distance.store(hit.t + dot3(origin.load() - cone_origin.load(), ray.direction.load()));
                   incoming_width.store(width.load() + cone_distance.load() * spread.load());
               }
               auto vertex = interaction(scene, materials, hit, ray.direction.load(), chain.rough, chain.mapped,
                                         incoming_width.load());
               // Projection replays the requested event, never infers it from
               // the material or changes branches during Newton iteration.
               vertex.event.store(extract<1>(chain.vertices.read(result.vertices.load())));
               const auto &surface = vertex.surface;
               if_(!vertex.null_boundary.load() &
                       !matches(chain, result.vertices.load(), hit.instance_index, vertex.event.load()),
                   [&] {
                       // Visibility is independent of projection. An unrelated obstacle
                       // must not prevent Newton from reaching its intended caster.
                       origin.store(offset_ray_origin(surface.position.load(), surface.ng.load(), ray.direction.load(),
                                                      surface.position_error.load()));
                       continue_();
                   });
               if_(!vertex.null_boundary.load() & !vertex.supported.load(), [&] { break_(); });
               const auto distance = dot3(surface.position.load() - ray.position.load(), ray.direction.load());
               const auto pu = ray.intersect_derivative(ray.dpdu.load(), ray.dddu.load(), distance, surface.ng.load());
               const auto pv = ray.intersect_derivative(ray.dpdv.load(), ray.dddv.load(), distance, surface.ng.load());
               Var<runes::float2> incoming_d_width = runes::float2{};
               if (chain.mapped) {
                   const auto dt = make_float2(dot3(pu - ray.dpdu.load(), ray.direction.load()),
                                               dot3(pv - ray.dpdv.load(), ray.direction.load()));
                   incoming_d_width.store(d_width.load() + scale(d_spread.load(), cone_distance.load()) +
                                          scale(dt, spread.load()));
               }
               if_(vertex.null_boundary.load(), [&] {
                   segment(ray.position.load(), surface.position.load(), ray.direction.load(), hit, true);
                   ray.position.store(surface.position.load());
                   ray.dpdu.store(pu);
                   ray.dpdv.store(pv);
                   if (chain.mapped) {
                       width.store(incoming_width.load());
                       d_width.store(incoming_d_width.load());
                   }
                   origin.store(offset_ray_origin(surface.position.load(), surface.ng.load(), ray.direction.load(),
                                                  surface.position_error.load()));
                   if (chain.mapped) cone_origin.store(origin.load());
                   continue_();
               });

               if (chain.mapped)
                   if_((rough_vertex(vertex) != (((chain.rough_mask.load() >> result.vertices.load()) & 1u) != 0u)) |
                           !same_vertex_piece(materials, scene.instance_materials->read(hit.instance_index), hit,
                                              vertex, chain, result.vertices.load()),
                       [&] { break_(); });

               const auto scattered = sample_conditioned(vertex, chain, result.vertices.load());
               if_(!accepted_event(vertex.event.load(), scattered), [&] { break_(); });

               Var<runes::float3> du = ray.dddu.load(), dv = ray.dddv.load();
               if constexpr (Differential) {
                   Var<runes::float3> n = scattering_normal(vertex, chain, result.vertices.load());
                   if_(dot3(n.load(), ray.direction.load()) > 0.f, [&] { n.store(-n.load()); });
                   Var<runes::float3> nu = runes::float3{}, nv = runes::float3{};
                   Var<runes::float3> macro_u = runes::float3{}, macro_v = runes::float3{};
                   Var<float> broaden_u = 0.f, broaden_v = 0.f;
                   if (chain.mapped) {
                       for_(2u, [&](UInt axis) {
                           Var<runes::float3> dp = pu, dd = ray.dddu.load();
                           Var<float> dw = extract<0>(incoming_d_width.load());
                           if_(axis == 1u, [&] {
                               dp.store(pv);
                               dd.store(ray.dddv.load());
                               dw.store(extract<1>(incoming_d_width.load()));
                           });
                           const auto d =
                               mapped_vertex_differential(scene, materials, hit, vertex, chain, result.vertices.load(),
                                                          dp.load(), -dd.load(), incoming_width.load(), dw.load());
                           Var<runes::float3> oriented = d.scattering_normal;
                           if_(dot3(n.load(), scattering_normal(vertex, chain, result.vertices.load())) < 0.f,
                               [&] { oriented.store(-oriented.load()); });
                           if_else(
                               axis == 0u,
                               [&] {
                                   nu.store(oriented.load());
                                   macro_u.store(d.normal);
                                   broaden_u.store(d.broadening);
                               },
                               [&] {
                                   nv.store(oriented.load());
                                   macro_v.store(d.normal);
                                   broaden_v.store(d.broadening);
                               });
                       });
                   } else {
                       const ScatteringNormalDifferential normal{scene,   hit, vertex, chain, result.vertices.load(),
                                                                 n.load()};
                       nu.store(normal.evaluate(pu));
                       nv.store(normal.evaluate(pv));
                   }
                   const auto ci = clamp(-dot3(n.load(), ray.direction.load()), 0.f, 1.f);
                   if_else(
                       vertex.event.load() == static_cast<unsigned>(Event::Reflection),
                       [&] {
                           du.store(reflect_derivative(ray.direction.load(), ray.dddu.load(), n.load(), nu.load()));
                           dv.store(reflect_derivative(ray.direction.load(), ray.dddv.load(), n.load(), nv.load()));
                       },
                       [&] {
                           if_(vertex.eta.load() != 1.f, [&] {
                               const auto mu = 1.f / vertex.eta.load();
                               const auto ct =
                                   sqrt(1.f - maximum(1.f - ci * ci, 0.f) / (vertex.eta.load() * vertex.eta.load()));
                               const auto q = ci / vertex.eta.load() - ct;
                               auto derivative = [&](V3 dd, V3 dn) {
                                   const auto dc = -dot3(dn, ray.direction.load()) - dot3(n.load(), dd);
                                   return scale(dd, mu) + scale(n.load(), (mu - mu * mu * ci / ct) * dc) + scale(dn, q);
                               };
                               du.store(derivative(ray.dddu.load(), nu.load()));
                               dv.store(derivative(ray.dddv.load(), nv.load()));
                           });
                       });
                   if (chain.mapped) {
                       const auto broadening = scattering_broadening(materials.features, vertex.material);
                       auto cone = [&](V3 dns, V3 dd, V3 dwi, F dw, F ds, F db) {
                           return scatter_cone_differential(
                               surface, dns, -dd, scattered.wi.load(), dwi, scattered.eta.load(), !rough_vertex(vertex),
                               transmits(scattered), broadening, db, incoming_width.load(), spread.load(), dw, ds);
                       };
                       const auto cu =
                           cone(macro_u.load(), ray.dddu.load(), du.load(), extract<0>(incoming_d_width.load()),
                                extract<0>(d_spread.load()), broaden_u.load());
                       const auto cv =
                           cone(macro_v.load(), ray.dddv.load(), dv.load(), extract<1>(incoming_d_width.load()),
                                extract<1>(d_spread.load()), broaden_v.load());
                       width.store(extract<0>(cu));
                       spread.store(extract<1>(cu));
                       d_width.store(make_float2(extract<2>(cu), extract<2>(cv)));
                       d_spread.store(make_float2(extract<3>(cu), extract<3>(cv)));
                   }
               } else if (chain.mapped) {
                   width.store(incoming_width.load());
                   advance_ray_cone(width, spread, surface, scattered.wi.load(), scattered.eta.load(),
                                    !rough_vertex(vertex), transmits(scattered),
                                    scattering_broadening(materials.features, vertex.material));
               }
               segment(ray.position.load(), surface.position.load(), ray.direction.load(), hit, true);
               result.vertices.store(result.vertices.load() + (1u));
               result.weight.store(result.weight.load() * (scale(scattered.weight.load(), scattered.pdf.value.load())));
               ray.position.store(surface.position.load());
               ray.direction.store(normalized(scattered.wi.load()));
               ray.dpdu.store(pu);
               ray.dpdv.store(pv);
               ray.dddu.store(du.load());
               ray.dddv.store(dv.load());
               origin.store(offset_ray_origin(surface.position.load(), surface.ng.load(), ray.direction.load(),
                                              surface.position_error.load()));
               if (chain.mapped) cone_origin.store(origin.load());
           });
    if_(chain.valid.load() & (chain.count.load() > 0u) & (result.vertices.load() == chain.count.load()), [&] {
        if_else(
            target.directional,
            [&] {
                result.position.store(ray.direction.load());
                result.last_direction.store(ray.direction.load());
                result.dpdu.store(ray.dddu.load());
                result.dpdv.store(ray.dddv.load());
                result.valid.store(dot3(ray.direction.load(), target.normal) > 0.f);
                const Hit endpoint{Bool{false}, Float{ray_max}, UInt{~0u}, UInt{~0u}, Float2{runes::float2{}}};
                segment(ray.position.load(), ray.position.load(), ray.direction.load(), endpoint, false);
            },
            [&] {
                const auto cosine = dot3(ray.direction.load(), target.normal);
                if_(absolute(cosine) > 1e-7f, [&] {
                    const auto end = dot3(target.position - origin.load(), target.normal) / cosine;
                    if_(end > 0.f, [&] {
                        result.position.store(origin.load() + scale(ray.direction.load(), end));
                        result.last_direction.store(ray.direction.load());
                        const auto distance = dot3(result.position.load() - ray.position.load(), ray.direction.load());
                        result.dpdu.store(
                            ray.intersect_derivative(ray.dpdu.load(), ray.dddu.load(), distance, target.normal));
                        result.dpdv.store(
                            ray.intersect_derivative(ray.dpdv.load(), ray.dddv.load(), distance, target.normal));
                        result.valid.store(true);
                        const Hit endpoint{Bool{false}, Float{end}, UInt{~0u}, UInt{~0u}, Float2{runes::float2{}}};
                        segment(ray.position.load(), result.position.load(), ray.direction.load(), endpoint, false);
                    });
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
    result.chain.store(chain);
    Var<runes::float3> endpoint_position = target.position;
    Var<float> distance2 = dot3(target.position - receiver.position.load(), target.position - receiver.position.load());
    if_(target.directional, [&] {
        endpoint_position.store(target.normal);
        distance2.store(1.f);
    });
    const auto distance_scale = maximum(sqrt(distance2.load()), 1e-20f);
    const Frame endpoint_frame{target.normal};
    Var<runes::float3> direction = normalized(seed), best_direction = direction.load(), step = runes::float3{};
    Var<float> best_error = std::numeric_limits<float>::max();
    Var<float> damping = .1f;
    if_(result.chain.valid.load(), [&] {
        result.failure.store(static_cast<unsigned>(SolveFailure::IterationLimit));
        for_(0u, 64u, 1u, [&](UInt iteration) {
            const auto path = walk(scene, materials, receiver, target, direction.load(), result.chain,
                                   [](V3, V3, V3, const Hit &, bool) {});
            const auto residual = path.position.load() - endpoint_position.load();
            const auto normalized_residual = scale(residual, 1.f / distance_scale);
            const auto error = dot3(normalized_residual, normalized_residual);
            if_(path.valid.load() & (error < best_error.load()), [&] {
                const auto a = dot3(endpoint_frame.tangent.load(), path.dpdu.load()),
                           b = dot3(endpoint_frame.tangent.load(), path.dpdv.load());
                const auto c = dot3(endpoint_frame.bitangent.load(), path.dpdu.load()),
                           d = dot3(endpoint_frame.bitangent.load(), path.dpdv.load());
                const auto scale_j = maximum(maximum(absolute(a), absolute(b)), maximum(absolute(c), absolute(d)));
                if_(!(scale_j > 0.f) | !isfinite(scale_j), [&] {
                    result.failure.store(static_cast<unsigned>(SolveFailure::Singular));
                    break_();
                });
                const auto an = a / scale_j, bn = b / scale_j, cn = c / scale_j, dn = d / scale_j;
                const auto determinant = an * dn - bn * cn;
                if_((determinant == 0.f) | !isfinite(determinant), [&] {
                    result.failure.store(static_cast<unsigned>(SolveFailure::Singular));
                    break_();
                });
                const auto x = dot3(endpoint_frame.tangent.load(), residual) / scale_j,
                           y = dot3(endpoint_frame.bitangent.load(), residual) / scale_j;
                const auto du = (bn * y - dn * x) / determinant, dv = (cn * x - an * y) / determinant;
                // Near critical angles J amplifies the rounding of a unit ray.
                // Keep angular convergence and allow for amplified roundoff;
                // this small FP32 allowance is not a universal error bound.
                const auto norm_j = scale_j * sqrt(an * an + bn * bn + cn * cn + dn * dn);
                const auto tolerance = (1e-5f * sqrt(distance2.load()) + 0x1p-21f * norm_j) / distance_scale;
                if_((error <= tolerance * tolerance) & (du * du + dv * dv <= angular_tolerance * angular_tolerance),
                    [&] {
                        result.geometry.store((1.f / (scale_j * absolute(determinant))) / scale_j);
                        result.valid.store((result.geometry.load() > 0.f) & isfinite(result.geometry.load()) &
                                           finite3(path.weight.load()));
                        result.reversed.store(determinant < 0.f);
                        result.direction.store(direction.load());
                        result.last_direction.store(path.last_direction.load());
                        result.weight.store(path.weight.load());
                        result.vertices.store(path.vertices.load());
                        result.failure.store(static_cast<unsigned>(SolveFailure::Arithmetic));
                        if_(result.valid.load(),
                            [&] { result.failure.store(static_cast<unsigned>(SolveFailure::None)); });
                        // Polish converged roots before tracing visibility. A
                        // merely tolerance-sized endpoint error can turn an
                        // emitter endpoint into a spurious shadow occluder.
                        // Keep this accepted result if FP32 prevents progress.
                        if_(du * du + dv * dv <= 1e-16f, [&] { break_(); });
                        damping.store(1.f);
                    });
                best_direction.store(direction.load());
                best_error.store(error);
                const Frame frame{direction.load()};
                step.store(scale(scale(frame.tangent.load(), du) + scale(frame.bitangent.load(), dv), damping.load()));
                damping.store(minimum(1.f, damping.load() * 2.f));
                direction.store(normalized(best_direction.load() + step.load()));
                continue_();
            });
            if_(iteration == 0u, [&] {
                result.failure.store(static_cast<unsigned>(SolveFailure::Projection));
                break_();
            });
            if_(result.valid.load(), [&] { break_(); });
            step.store(scale(step.load(), .5f));
            damping.store(damping.load() * .5f);
            direction.store(normalized(best_direction.load() + step.load()));
        });
    });
    if_(result.valid.load(), [&] { result.failure.store(static_cast<unsigned>(SolveFailure::None)); });
    return result;
}

inline Connection solve(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                        const Target &target, U max_vertices, V3 seed, U mask = UInt{0u}) {
    Chain chain;
    trace_chain(scene, materials, receiver, seed, max_vertices, chain, mask);
    return solve(scene, materials, receiver, target, chain, seed);
}

inline Connection solve(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                        const Target &target, U max_vertices) {
    return solve(scene, materials, receiver, target, max_vertices,
                 normalized(target.position - receiver.position.load()));
}

inline Bool same_root(const Connection &a, const Chain &chain, V3 direction, const Bool &reversed) {
    const auto difference = a.direction.load() - direction;
    return a.valid.load() & (a.reversed.load() == reversed) & same_chain(a.chain, chain) &
           (dot3(difference, difference) < root_tolerance * root_tolerance);
}

} // namespace sowilo::gpu::manifold
