#pragma once
#include "integrator/manifold.hpp"
namespace sowilo::gpu::sms_solver {
using namespace manifold;
// Row-major 2x2 blocks. Positions move in orthonormal geometric tangent frames.
inline Float2 mul(V4 m, V2 v) {
    return make_float2(extract<0>(m) * extract<0>(v) + extract<1>(m) * extract<1>(v),
                       extract<2>(m) * extract<0>(v) + extract<3>(m) * extract<1>(v));
}
inline Float4 mul(V4 a, V4 b) {
    const auto x = mul(a, make_float2(extract<0>(b), extract<2>(b)));
    const auto y = mul(a, make_float2(extract<1>(b), extract<3>(b)));
    return make_float4(extract<0>(x), extract<0>(y), extract<1>(x), extract<1>(y));
}
inline Float4 columns(V2 x, V2 y) { return make_float4(extract<0>(x), extract<0>(y), extract<1>(x), extract<1>(y)); }
struct Vertices {
    runes::Array<runes::uint2, max_chain_vertices> ids;
    runes::Array<runes::float2, max_chain_vertices> bary;
    runes::Array<runes::float3, max_chain_vertices> positions, normals;
    Hit hit(U i) const {
        const auto id = ids.read(i);
        return {Bool{true}, Float{0.f}, extract<0>(id), extract<1>(id), bary.read(i)};
    }
    void write(const GpuScene &scene, U i, const Hit &h) {
        const auto data = triangle_hit_data(scene, h);
        ids.write(i, make_uint2(h.instance_index, h.primitive_index));
        bary.write(i, h.barycentrics);
        positions.write(i, data.position);
        normals.write(i, data.ng);
    }
    void store(const Vertices &other, U n) {
        for_(n, [&](UInt i) {
            ids.write(i, other.ids.read(i));
            bary.write(i, other.bary.read(i));
            positions.write(i, other.positions.read(i));
            normals.write(i, other.normals.read(i));
        });
    }
};
struct Constraint {
    Float2 residual;
    Float4 lower, diagonal, upper;
};
inline Constraint constraint(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                             const Target &target, const Chain &chain, const Vertices &vertices, U i,
                             bool derivatives = true) {
    const auto p = vertices.positions.read(i);
    Var<runes::float3> before = receiver.position.load(), after = target.position;
    if_(i > 0u, [&] { before.store(vertices.positions.read(i - 1u)); });
    if_(i + 1u < chain.count.load(), [&] { after.store(vertices.positions.read(i + 1u)); });
    const auto incoming = before.load() - p;
    const auto length_in = sqrt(dot3(incoming, incoming));
    const auto wo = normalized(incoming);
    Var<runes::float3> wi = normalized(after.load() - p);
    Var<float> inverse_out = 1.f / sqrt(dot3(after.load() - p, after.load() - p));
    if_(target.directional & (i + 1u == chain.count.load()), [&] {
        wi.store(target.normal);
        inverse_out.store(0.f);
    });
    auto interaction = manifold::interaction(scene, materials, vertices.hit(i), -wo, chain.rough);
    const auto n = scattering_normal(interaction, chain, i);
    Var<float> eta = 1.f;
    if_(extract<1>(chain.vertices.read(i)) == static_cast<unsigned>(Event::Transmission),
        [&] { eta.store(interaction.eta.load()); });
    const auto q = scale(wo + scale(wi.load(), eta.load()), 1.f / (1.f + eta.load()));
    const Frame frame{n};
    const auto t = frame.tangent.load(), b = frame.bitangent.load();
    auto project = [&](V3 dq) { return make_float2(dot3(t, dq), dot3(b, dq)); };
    if (!derivatives) return {project(q), Float4{runes::float4{}}, Float4{runes::float4{}}, Float4{runes::float4{}}};
    const ScatteringNormalDifferential normal_derivative{scene, vertices.hit(i), interaction, chain, i, n};
    Var<runes::float3> up = runes::float3{0, 0, 1};
    if_(absolute(extract<2>(n)) >= .9999f, [&] { up.store(runes::float3{0, 1, 0}); });
    const auto cross_n = cross3(up.load(), n);
    const auto inverse_tangent_length = 1.f / sqrt(dot3(cross_n, cross_n));
    auto angular = [&](V3 w, V3 dp, F inv_distance) { return scale(dp - scale(w, dot3(w, dp)), inv_distance); };
    auto lower = [&](V3 dp) { return project(scale(angular(wo, dp, 1.f / length_in), 1.f / (1.f + eta.load()))); };
    auto upper = [&](V3 dp) {
        return project(scale(angular(wi.load(), dp, inverse_out.load()), eta.load() / (1.f + eta.load())));
    };
    auto diagonal = [&](V3 dp) {
        const auto dn = normal_derivative.evaluate(dp);
        const auto raw = cross3(up.load(), dn);
        const auto dt = scale(raw - scale(t, dot3(t, raw)), inverse_tangent_length);
        const auto db = cross3(dn, t) + cross3(n, dt);
        const auto dq =
            scale(-angular(wo, dp, 1.f / length_in) - scale(angular(wi.load(), dp, inverse_out.load()), eta.load()),
                  1.f / (1.f + eta.load()));
        return project(dq) + make_float2(dot3(dt, q), dot3(db, q));
    };
    const Frame here{vertices.normals.read(i)};
    Var<runes::float4> a = runes::float4{}, c = runes::float4{};
    if_(i > 0u, [&] {
        const Frame prev{vertices.normals.read(i - 1u)};
        a.store(columns(lower(prev.tangent.load()), lower(prev.bitangent.load())));
    });
    if_(i + 1u < chain.count.load(), [&] {
        const Frame next{vertices.normals.read(i + 1u)};
        c.store(columns(upper(next.tangent.load()), upper(next.bitangent.load())));
    });
    return {project(q), a.load(), columns(diagonal(here.tangent.load()), diagonal(here.bitangent.load())), c.load()};
}
inline Float error(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver, const Target &target,
                   const Chain &chain, const Vertices &vertices) {
    Var<float> result = 0.f;
    for_(chain.count.load(), [&](UInt i) {
        const auto c = constraint(scene, materials, receiver, target, chain, vertices, i, false).residual;
        const auto x = extract<0>(c), y = extract<1>(c);
        result.store(maximum(result.load(), x * x + y * y));
    });
    return result.load();
}
inline Connection solve(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                        const Target &target, U budget, V3 seed, U events, const OffsetNormals *offsets = nullptr,
                        const Configuration *configuration = nullptr, const Chain *required_chain = nullptr,
                        Bool filter_topology = Bool{true}) {
    Chain chain;
    chain.rough = offsets != nullptr;
    if (offsets) chain.offsets.store(*offsets);
    trace_chain(scene, materials, receiver, seed, budget, chain, events, nullptr, configuration);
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
        Var<std::uint32_t> count = 0u;
        (void)walk(scene, materials, receiver, target, seed, chain, [&](V3, V3, V3, const Hit &hit, bool boundary) {
            if (boundary) {
                Var<bool> scattering = true;
                if (scene.has_medium_interfaces)
                    scattering.store((extract<3>(scene.instance_media->read(hit.instance_index)) & 2u) == 0u);
                if_(scattering.load() & (count.load() < chain.count.load()), [&] {
                    vertices.write(scene, count.load(), hit);
                    count.store(count.load() + 1u);
                });
            }
        });
        if_(count.load() == chain.count.load(), [&] {
            result.failure.store(static_cast<unsigned>(SolveFailure::IterationLimit));
            for_(0u, 32u, 1u, [&](UInt) {
                // The residual and Jacobian share the same interaction,
                // directions and shading frame. Record each constraint once;
                // backtracking still evaluates only its cheaper residual.
                runes::Array<runes::float4, max_chain_vertices> lower, diagonal_blocks, upper;
                runes::Array<runes::float2, max_chain_vertices> rhs, step;
                Var<float> residual_max = 0.f;
                for_(chain.count.load(), [&](UInt i) {
                    const auto block = constraint(scene, materials, receiver, target, chain, vertices, i);
                    lower.write(i, block.lower);
                    diagonal_blocks.write(i, block.diagonal);
                    upper.write(i, block.upper);
                    rhs.write(i, -block.residual);
                    const auto x = extract<0>(block.residual), y = extract<1>(block.residual);
                    residual_max.store(maximum(residual_max.load(), x * x + y * y));
                });
                const auto residual = residual_max.load();
                if_(!isfinite(residual), [&] {
                    result.failure.store(static_cast<unsigned>(SolveFailure::Arithmetic));
                    break_();
                });
                if_(residual < 1e-12f, [&] {
                    // A final direction-space polish checks actual ray replay,
                    // endpoint precision and the independent transfer Jacobian.
                    result.store(
                        manifold::solve(scene, materials, receiver, target, chain,
                                        normalized(vertices.positions.read(UInt{0u}) - receiver.position.load())));
                    break_();
                });
                Var<bool> invertible = true;
                for_(chain.count.load(), [&](UInt i) {
                    Var<runes::float4> diagonal = diagonal_blocks.read(i);
                    Var<runes::float2> right = rhs.read(i);
                    if_(i > 0u, [&] {
                        diagonal.store(diagonal.load() - mul(lower.read(i), upper.read(i - 1u)));
                        right.store(right.load() - mul(lower.read(i), rhs.read(i - 1u)));
                    });
                    const auto m = diagonal.load();
                    const auto magnitude = maximum(maximum(absolute(extract<0>(m)), absolute(extract<1>(m))),
                                                   maximum(absolute(extract<2>(m)), absolute(extract<3>(m))));
                    if_(!(magnitude > 0.f) | !isfinite(magnitude), [&] {
                        invertible.store(false);
                        break_();
                    });
                    const auto a = extract<0>(m) / magnitude, b = extract<1>(m) / magnitude,
                               c = extract<2>(m) / magnitude, d = extract<3>(m) / magnitude;
                    const auto det = a * d - b * c;
                    if_((det == 0.f) | !isfinite(det), [&] {
                        invertible.store(false);
                        break_();
                    });
                    const auto inverse = make_float4(d / (det * magnitude), -b / (det * magnitude),
                                                     -c / (det * magnitude), a / (det * magnitude));
                    upper.write(i, mul(inverse, upper.read(i)));
                    rhs.write(i, mul(inverse, right.load()));
                });
                if_(!invertible.load(), [&] {
                    result.failure.store(static_cast<unsigned>(SolveFailure::Singular));
                    break_();
                });
                for_(chain.count.load(), [&](UInt k) {
                    const auto i = chain.count.load() - 1u - k;
                    Var<runes::float2> value = rhs.read(i);
                    if_(k > 0u, [&] { value.store(value.load() - mul(upper.read(i), step.read(i + 1u))); });
                    step.write(i, value.load());
                });
                Var<bool> accepted = false;
                Var<float> damping = 1.f;
                for_(0u, 12u, 1u, [&](UInt) {
                    Vertices candidate;
                    Var<bool> projected = true;
                    for_(chain.count.load(), [&](UInt i) {
                        const Frame basis{vertices.normals.read(i)};
                        const auto delta = scale(scale(basis.tangent.load(), extract<0>(step.read(i))) +
                                                     scale(basis.bitangent.load(), extract<1>(step.read(i))),
                                                 damping.load());
                        const auto p = vertices.positions.read(i) + delta;
                        const auto local_scale = sqrt(dot3(vertices.positions.read(i) - receiver.position.load(),
                                                           vertices.positions.read(i) - receiver.position.load()));
                        const auto radius = maximum(2.f * sqrt(dot3(delta, delta)), 1e-4f * local_scale);
                        if_(!finite3(p) | !isfinite(radius) | !(radius > 0.f), [&] {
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
                    });
                    if_(projected.load(), [&] {
                        const auto next = error(scene, materials, receiver, target, chain, candidate);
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
        });
    });
    return result;
}
} // namespace sowilo::gpu::sms_solver
