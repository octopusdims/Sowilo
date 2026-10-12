#pragma once

#include "integrator/sms_solver.hpp"
#include "integrator/manifold_blocks.hpp"

namespace sowilo::gpu::sms_mapped_solver {
using namespace manifold;
namespace block = manifold::blocks;

// Two geometric tangent coordinates and the outgoing cone width/spread at
// each vertex. Keeping the cone in the state preserves a tridiagonal system:
// a filtered normal depends only on this vertex and the preceding cone.
struct Vertices : sms_solver::Vertices {
    runes::Array<runes::float2, max_chain_vertices> cones;
    void store(const Vertices &other, U count) {
        sms_solver::Vertices::store(other, count);
        for_(count, [&](UInt i) { cones.write(i, other.cones.read(i)); });
    }
};
struct Constraint {
    Var<runes::float4> residual = runes::float4{};
    block::Matrix lower, diagonal, upper;
    Var<bool> valid = false;
};
inline Constraint constraint(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                             const Target &target, const Chain &chain, const Vertices &vertices, U i, F length_scale,
                             bool derivatives = true) {
    Constraint result;
    const auto p = vertices.positions.read(i);
    Var<runes::float3> before = receiver.position.load(), after = target.position;
    Var<runes::float2> incoming = make_float2(receiver.manifold_width.load(), receiver.manifold_spread.load());
    if_(i > 0u, [&] {
        before.store(vertices.positions.read(i - 1u));
        incoming.store(vertices.cones.read(i - 1u));
    });
    if_(i + 1u < chain.count.load(), [&] { after.store(vertices.positions.read(i + 1u)); });
    const auto delta_in = before.load() - p;
    const auto length_in = sqrt(dot3(delta_in, delta_in)), inverse_in = 1.f / length_in;
    const auto wo = normalized(delta_in);
    Var<runes::float3> wi = normalized(after.load() - p);
    Var<float> inverse_out = 1.f / sqrt(dot3(after.load() - p, after.load() - p));
    if_(target.directional & (i + 1u == chain.count.load()), [&] {
        wi.store(target.normal);
        inverse_out.store(0.f);
    });
    const auto spread = extract<1>(incoming.load());
    const auto width = extract<0>(incoming.load()) + length_in * spread;
    const auto vertex = interaction(scene, materials, vertices.hit(i), -wo, chain.rough, true, width);
    const auto n = scattering_normal(vertex, chain, i);
    const auto transmission = extract<1>(chain.vertices.read(i)) == static_cast<unsigned>(Event::Transmission);
    Var<float> eta = 1.f;
    if_(transmission, [&] { eta.store(vertex.eta.load()); });
    const auto q = scale(wo + scale(wi.load(), eta.load()), 1.f / (1.f + eta.load()));
    const Frame frame{n};
    const auto t = frame.tangent.load(), b = frame.bitangent.load();
    auto project = [&](V3 value) { return make_float2(dot3(t, value), dot3(b, value)); };
    const auto angular_residual = project(q);
    const auto broadening = scattering_broadening(materials.features, vertex.material);
    Var<float> out_width = width, out_spread = spread;
    advance_ray_cone(out_width, out_spread, vertex.surface, wi.load(), eta.load(), !rough_vertex(vertex), transmission,
                     broadening);
    const auto here_cone = vertices.cones.read(i);
    result.residual.store(make_float4(extract<0>(angular_residual), extract<1>(angular_residual),
                                      (extract<0>(here_cone) - out_width.load()) / length_scale,
                                      extract<1>(here_cone) - out_spread.load()));
    result.valid.store(vertex.supported.load() & (length_in > 0.f) & block::finite(result.residual.load()) &
                       (rough_vertex(vertex) == (((chain.rough_mask.load() >> i) & 1u) != 0u)) &
                       same_vertex_piece(materials, scene.instance_materials->read(vertices.hit(i).instance_index),
                                         vertices.hit(i), vertex, chain, i));
    if (!derivatives) return result;

    Var<runes::float3> up = runes::float3{0, 0, 1};
    if_(absolute(extract<2>(n)) >= .9999f, [&] { up.store(runes::float3{0, 1, 0}); });
    runes::Array<runes::float4, 12> columns;
    for_(12u, [&](UInt j) {
        const auto which = j / 4u, coordinate = j % 4u;
        Var<runes::float3> dp = runes::float3{}, d_before = runes::float3{}, d_after = runes::float3{};
        Var<float> d_prev_width = 0.f, d_prev_spread = 0.f, d_here_width = 0.f, d_here_spread = 0.f;
        auto position_direction = [&](U vertex_index) {
            const Frame basis{vertices.normals.read(vertex_index)};
            Var<runes::float3> direction = basis.tangent.load();
            if_(coordinate == 1u, [&] { direction.store(basis.bitangent.load()); });
            return direction.load();
        };
        if_((which == 0u) & (i > 0u), [&] {
            if_(coordinate < 2u, [&] { d_before.store(position_direction(i - 1u)); });
            if_(coordinate == 2u, [&] { d_prev_width.store(1.f); });
            if_(coordinate == 3u, [&] { d_prev_spread.store(1.f); });
        });
        if_(which == 1u, [&] {
            if_(coordinate < 2u, [&] { dp.store(position_direction(i)); });
            if_(coordinate == 2u, [&] { d_here_width.store(1.f); });
            if_(coordinate == 3u, [&] { d_here_spread.store(1.f); });
        });
        if_((which == 2u) & (i + 1u < chain.count.load()) & (coordinate < 2u),
            [&] { d_after.store(position_direction(i + 1u)); });
        const auto d_length = dot3(wo, d_before.load() - dp.load());
        const auto d_width = d_prev_width.load() + d_length * spread + length_in * d_prev_spread.load();
        auto angular = [&](V3 w, V3 delta, F inverse) { return scale(delta - scale(w, dot3(w, delta)), inverse); };
        const auto d_wo = angular(wo, d_before.load() - dp.load(), inverse_in);
        const auto d_wi = angular(wi.load(), d_after.load() - dp.load(), inverse_out.load());
        Var<runes::float3> d_normal = runes::float3{}, d_scattering = runes::float3{};
        Var<float> d_broadening = 0.f;
        // Only the preceding state and this vertex's position change its
        // mapped geometry/texture inputs. Its outgoing cone and all following
        // coordinates have exactly zero input differentials. The following
        // position still changes wi and the cone constraint below.
        if_(((which == 0u) & (i > 0u)) | ((which == 1u) & (coordinate < 2u)), [&] {
            const auto d = mapped_vertex_differential(scene, materials, vertices.hit(i), vertex, chain, i, dp.load(),
                                                      d_wo, width, d_width);
            d_normal.store(d.normal);
            d_scattering.store(d.scattering_normal);
            d_broadening.store(d.broadening);
        });
        const auto dt = normalization_derivative(cross3(up.load(), n), cross3(up.load(), d_scattering.load()));
        const auto db = cross3(d_scattering.load(), t) + cross3(n, dt);
        const auto dq = scale(d_wo + scale(d_wi, eta.load()), 1.f / (1.f + eta.load()));
        const auto da = project(dq) + make_float2(dot3(dt, q), dot3(db, q));
        const auto dc = scatter_cone_differential(vertex.surface, d_normal.load(), d_wo, wi.load(), d_wi, eta.load(),
                                                  !rough_vertex(vertex), transmission, broadening, d_broadening.load(),
                                                  width, spread, d_width, d_prev_spread.load());
        columns.write(j,
                      make_float4(extract<0>(da), extract<1>(da), (d_here_width.load() - extract<2>(dc)) / length_scale,
                                  d_here_spread.load() - extract<3>(dc)));
    });
    auto transpose = [&](block::Matrix &matrix, unsigned offset) {
        for_(4u, [&](UInt row) {
            matrix.rows.write(row, make_float4(block::component(columns.read(UInt{offset}), row),
                                               block::component(columns.read(UInt{offset + 1u}), row),
                                               block::component(columns.read(UInt{offset + 2u}), row),
                                               block::component(columns.read(UInt{offset + 3u}), row)));
        });
    };
    transpose(result.lower, 0u);
    transpose(result.diagonal, 4u);
    transpose(result.upper, 8u);
    return result;
}

inline void initialize_cones(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                             const Target &target, const Chain &chain, Vertices &vertices) {
    Var<runes::float3> before = receiver.position.load();
    Var<float> width = receiver.manifold_width.load(), spread = receiver.manifold_spread.load();
    for_(chain.count.load(), [&](UInt i) {
        const auto p = vertices.positions.read(i), delta = before.load() - p;
        width.store(width.load() + sqrt(dot3(delta, delta)) * spread.load());
        const auto vertex =
            interaction(scene, materials, vertices.hit(i), -normalized(delta), chain.rough, true, width.load());
        Var<runes::float3> after = target.position;
        if_(i + 1u < chain.count.load(), [&] { after.store(vertices.positions.read(i + 1u)); });
        Var<runes::float3> wi = normalized(after.load() - p);
        if_(target.directional & (i + 1u == chain.count.load()), [&] { wi.store(target.normal); });
        const auto transmission = extract<1>(chain.vertices.read(i)) == static_cast<unsigned>(Event::Transmission);
        Var<float> eta = 1.f;
        if_(transmission, [&] { eta.store(vertex.eta.load()); });
        advance_ray_cone(width, spread, vertex.surface, wi.load(), eta.load(), !rough_vertex(vertex), transmission,
                         scattering_broadening(materials.features, vertex.material));
        vertices.cones.write(i, make_float2(width.load(), spread.load()));
        before.store(p);
    });
}

inline Bool feasible_event(const Surface &receiver, const Target &target, const Chain &chain, const Vertices &vertices,
                           U i) {
    const auto p = vertices.positions.read(i), ng = vertices.normals.read(i);
    Var<runes::float3> before = receiver.position.load(), after = target.position;
    if_(i > 0u, [&] { before.store(vertices.positions.read(i - 1u)); });
    if_(i + 1u < chain.count.load(), [&] { after.store(vertices.positions.read(i + 1u)); });
    const auto incoming = dot3(before.load() - p, ng);
    Var<float> outgoing = dot3(after.load() - p, ng);
    if_(target.directional & (i + 1u == chain.count.load()), [&] { outgoing.store(dot3(target.normal, ng)); });
    const auto transmission = extract<1>(chain.vertices.read(i)) == static_cast<unsigned>(Event::Transmission);
    return isfinite(incoming) & isfinite(outgoing.load()) & (incoming != 0.f) & (outgoing.load() != 0.f) &
           (transmission == ((incoming > 0.f) != (outgoing.load() > 0.f)));
}

inline Float error(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver, const Target &target,
                   const Chain &chain, const Vertices &vertices, F length_scale) {
    Var<float> residual = 0.f;
    for_(chain.count.load(), [&](UInt i) {
        // A fixed reflection/transmission event must retain the BSDF's
        // geometric hemispheres. Reject impossible seeds/steps before texture
        // differentials and Newton backtracking. Every non-grazing valid root
        // retains an open feasible neighborhood in the proposal distribution.
        if_(!feasible_event(receiver, target, chain, vertices, i), [&] {
            residual.store(std::numeric_limits<float>::infinity());
            break_();
        });
        const auto c = constraint(scene, materials, receiver, target, chain, vertices, i, length_scale, false);
        if_(!c.valid.load(), [&] {
            residual.store(std::numeric_limits<float>::infinity());
            break_();
        });
        residual.store(maximum(residual.load(), block::dot(c.residual.load(), c.residual.load())));
    });
    return residual.load();
}

inline Connection solve(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                        const Target &target, U budget, V3 seed, U events, const OffsetNormals *offsets = nullptr,
                        const Configuration *configuration = nullptr, const Chain *required_chain = nullptr,
                        Bool filter_topology = Bool{true}) {
    Chain chain;
    chain.rough = offsets != nullptr;
    chain.mapped = true;
    if (offsets) chain.offsets.store(*offsets);
    ChainHits hits;
    trace_chain(scene, materials, receiver, seed, budget, chain, events, &hits, configuration);
    // Newton keeps the instance/event sequence fixed. A global allocation
    // proposal with another topology can never match the requested root.
    if (required_chain)
        if_(filter_topology & chain.valid.load(), [&] {
            if_(!same_topology(chain, *required_chain), [&] {
                chain.valid.store(false);
                if (scene.execution_counters) scene.execution_counters->add(UInt{14u});
            });
        });
    Connection result;
    result.chain.store(chain);
    if_(chain.valid.load(), [&] {
        Vertices vertices;
        for_(chain.count.load(), [&](UInt i) { vertices.write(scene, i, hits.read(i)); });
        {
            initialize_cones(scene, materials, receiver, target, chain, vertices);
            // Fixed over the solve; changing this scale would add derivatives
            // to the cone recurrence and change its convergence criterion.
            const auto first = vertices.positions.read(UInt{0u}) - receiver.position.load();
            const auto length_scale = maximum(sqrt(dot3(first, first)), 1e-20f);
            result.failure.store(static_cast<unsigned>(SolveFailure::IterationLimit));
            for_(32u, [&](UInt) {
                const auto residual = error(scene, materials, receiver, target, chain, vertices, length_scale);
                if_(!isfinite(residual), [&] {
                    result.failure.store(static_cast<unsigned>(SolveFailure::Projection));
                    break_();
                });
                if_(residual < 1e-12f, [&] {
                    result.store(
                        manifold::solve(scene, materials, receiver, target, chain,
                                        normalized(vertices.positions.read(UInt{0u}) - receiver.position.load())));
                    break_();
                });
                runes::Array<runes::float4, max_chain_vertices * 4u> upper;
                runes::Array<runes::float4, max_chain_vertices> rhs, step;
                Var<bool> invertible = true;
                for_(chain.count.load(), [&](UInt i) {
                    const auto c = constraint(scene, materials, receiver, target, chain, vertices, i, length_scale);
                    block::Matrix diagonal;
                    diagonal.store(c.diagonal);
                    Var<runes::float4> right = -c.residual.load();
                    if_(i > 0u, [&] {
                        block::Matrix previous;
                        for_(4u, [&](UInt row) { previous.rows.write(row, upper.read((i - 1u) * 4u + row)); });
                        diagonal.store(block::subtract(diagonal, block::multiply(c.lower, previous)));
                        right.store(right.load() - block::multiply(c.lower, rhs.read(i - 1u)));
                    });
                    const auto inverse = block::inverse(diagonal);
                    if_(!inverse.valid.load(), [&] {
                        invertible.store(false);
                        result.failure.store(static_cast<unsigned>(SolveFailure::Singular));
                        if_(inverse.arithmetic.load(),
                            [&] { result.failure.store(static_cast<unsigned>(SolveFailure::Arithmetic)); });
                        break_();
                    });
                    const auto product = block::multiply(inverse.matrix, c.upper);
                    for_(4u, [&](UInt row) { upper.write(i * 4u + row, product.rows.read(row)); });
                    rhs.write(i, block::multiply(inverse.matrix, right.load()));
                });
                if_(!invertible.load(), [&] { break_(); });
                for_(chain.count.load(), [&](UInt k) {
                    const auto i = chain.count.load() - 1u - k;
                    Var<runes::float4> value = rhs.read(i);
                    if_(k > 0u, [&] {
                        block::Matrix m;
                        for_(4u, [&](UInt row) { m.rows.write(row, upper.read(i * 4u + row)); });
                        value.store(value.load() - block::multiply(m, step.read(i + 1u)));
                    });
                    step.write(i, value.load());
                });
                Var<bool> accepted = false;
                Var<float> damping = 1.f;
                for_(12u, [&](UInt) {
                    Vertices candidate;
                    Var<bool> projected = true;
                    for_(chain.count.load(), [&](UInt i) {
                        const Frame basis{vertices.normals.read(i)};
                        const auto move = step.read(i);
                        const auto delta = scale(scale(basis.tangent.load(), extract<0>(move)) +
                                                     scale(basis.bitangent.load(), extract<1>(move)),
                                                 damping.load());
                        const auto cone = vertices.cones.read(i) +
                                          scale(make_float2(extract<2>(move), extract<3>(move)), damping.load());
                        const auto p = vertices.positions.read(i) + delta;
                        const auto radius = maximum(2.f * sqrt(dot3(delta, delta)), 1e-4f * length_scale);
                        if_(!finite3(p) | !isfinite(radius) | !(radius > 0.f) | !isfinite(extract<0>(cone)) |
                                !isfinite(extract<1>(cone)) | (extract<0>(cone) < 0.f) | (extract<1>(cone) < 0.f),
                            [&] {
                                projected.store(false);
                                break_();
                            });
                        const auto hit = trace_scene(
                            scene, Ray{p + scale(basis.normal, radius), -basis.normal, Float{0.f}, 2.f * radius});
                        if_(!hit.hit | (hit.instance_index != extract<0>(vertices.ids.read(i))), [&] {
                            projected.store(false);
                            break_();
                        });
                        candidate.write(scene, i, hit);
                        candidate.cones.write(i, cone);
                    });
                    if_(projected.load(), [&] {
                        const auto next = error(scene, materials, receiver, target, chain, candidate, length_scale);
                        if_(isfinite(next) & (next < residual), [&] {
                            vertices.store(candidate, chain.count.load());
                            accepted.store(true);
                        });
                    });
                    if_(accepted.load(), [&] { break_(); });
                    damping.store(damping.load() * .5f);
                });
                if_(!accepted.load(), [&] {
                    result.failure.store(static_cast<unsigned>(SolveFailure::Projection));
                    break_();
                });
            });
        }
    });
    return result;
}

} // namespace sowilo::gpu::sms_mapped_solver
