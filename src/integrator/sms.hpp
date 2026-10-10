#pragma once

#include "integrator/manifold_lighting.hpp"

namespace sowilo::gpu::sms {
using namespace manifold;

// Two uint4 rows per job: {trial low, trial high, RNG, complete},
// {absolute sample, initialized, reserved, reserved}. Pixel lanes exclusively
// own their rows. Replaying a path resumes the inverse estimate, not its RNG.
struct Workspace {
    BufferReadWrite<runes::uint4> jobs;
    BufferReadWrite<std::uint32_t> pending;
    UInt base, pixel, sample;
    unsigned trial_batch{};
    bool enabled{};
};

inline Float3 random_direction(const ManifoldSeeds &seeds, const GpuScene &scene, V3 receiver,
                               Var<std::uint32_t> &rng) {
    const auto mixture = random(rng);
    const auto u = random(rng), v = random(rng);
    const auto z = 1.f - 2.f * u, radius = sqrt(maximum(0.f, 1.f - z * z));
    const auto phi = 6.283185307179586f * v;
    Var<runes::float3> direction = make_float3(radius * cos(phi), radius * sin(phi), z);
    if (seeds.triangle_count) {
        if_(mixture < .75f, [&] {
            const auto selection = random(rng);
            Var<std::uint32_t> lo = 0u, hi = seeds.triangle_count - 1u;
            while_([&] { return lo.load() < hi.load(); },
                   [&] {
                       const auto mid = lo.load() + (hi.load() - lo.load()) / 2u;
                       if_else(
                           selection < seeds.triangle_cdf->read(mid), [&] { hi.store(mid); },
                           [&] { lo.store(mid + 1u); });
                   });
            const auto ref = seeds.triangles->read(lo.load());
            const auto triangle = world_triangle(scene, extract<0>(ref), extract<1>(ref));
            const auto root = sqrt(u);
            const auto delta = triangle.point(root * (1.f - v), root * v) - receiver;
            if_(absolute_max(delta) > 0.f, [&] { direction.store(normalized(delta)); });
        });
    }
    return direction.load();
}

inline Connection sample_root(const GpuScene &scene, const GpuMaterials &materials, const ManifoldSeeds &seeds,
                              const Surface &receiver, const Target &target, U budget, Var<std::uint32_t> &rng) {
    const auto direction = random_direction(seeds, scene, receiver.position.load(), rng);
    const auto events = sampling::pcg_step(rng);
    return solve(scene, materials, receiver, target, budget, direction, events);
}

inline Bool probe(const GpuScene &scene, const GpuMaterials &materials, const ManifoldSeeds &seeds,
                  const Surface &receiver, const Target &target, U budget, const Chain &chain, V3 direction,
                  const Bool &reversed, Var<std::uint32_t> &rng) {
    Var<bool> found = false;
    for_(0u, 4u, 1u, [&](UInt) {
        const auto candidate = sample_root(scene, materials, seeds, receiver, target, budget, rng);
        if_(same_root(candidate, chain, direction, reversed), [&] {
            found.store(true);
            break_();
        });
    });
    return found.load();
}

inline LightConnection sample(const GpuScene &scene, const GpuMaterials &materials, const GpuLightSet &lights,
                              const GpuLightSampler &light_sampler, const ManifoldSeeds &seeds, const Surface &receiver,
                              U budget, U selection, F u, F v, U initial_seed, U gate_seed, U inverse_seed,
                              const Workspace &workspace, U event) {
    LightConnection result;
    if (!lights.area.count) return result;
    const auto selected = sample_light_source(light_sampler, receiver.position.load(), selection);
    const auto source = lights.references->read(selected.id);
    if_(extract<0>(source) == static_cast<unsigned>(LightKind::Area), [&] {
        result.light.store(sample_area(lights.area, scene, extract<1>(source), u, v));
        result.light.pdf.store(area_pdf(result.light.pdf.value.load() * selected.pmf));
        const Target target{result.light.position.load(), result.light.normal.load()};
        Var<std::uint32_t> initial = initial_seed, gate = gate_seed;
        result.path.store(sample_root(scene, materials, seeds, receiver, target, budget, initial));
        result.path.valid.store(result.path.valid.load() &
                                (result.light.double_sided.load() |
                                 (dot3(result.light.normal.load(), -result.path.last_direction.load()) > 0.f)));
        if_(result.path.valid.load(), [&] {
            result.path.valid.store(probe(scene, materials, seeds, receiver, target, budget, result.path.chain,
                                          result.path.direction.load(), result.path.reversed.load(), gate));
        });
        if_(result.path.valid.load(), [&] {
            const auto row = 2u * (workspace.base + event);
            const auto key = workspace.jobs.read(row + 1u);
            Var<std::uint32_t> low = 0u, high = 0u, rng = inverse_seed, complete = 0u;
            if_((extract<1>(key) != 0u) & (extract<0>(key) == workspace.sample), [&] {
                const auto state = workspace.jobs.read(row);
                low.store(extract<0>(state));
                high.store(extract<1>(state));
                rng.store(extract<2>(state));
                complete.store(extract<3>(state));
            });
            for_(0u, workspace.trial_batch, 1u, [&](UInt) {
                if_(complete.load() != 0u, [&] { break_(); });
                const auto candidate = sample_root(scene, materials, seeds, receiver, target, budget, rng);
                low.store(low.load() + 1u);
                if_(low.load() == 0u, [&] {
                    high.store(high.load() + 1u);
                    if_(high.load() == 0u, [&] {
                        workspace.pending.write(workspace.pixel, workspace.pending.read(workspace.pixel) | 2u);
                        break_();
                    });
                });
                if_(same_root(candidate, result.path.chain, result.path.direction.load(), result.path.reversed.load()),
                    [&] { complete.store(1u); });
            });
            workspace.jobs.write(row, make_uint4(low.load(), high.load(), rng.load(), complete.load()));
            workspace.jobs.write(row + 1u, make_uint4(workspace.sample, UInt{1u}, UInt{0u}, UInt{0u}));
            if_else(
                complete.load() != 0u,
                [&] {
                    const auto trials = cast<float>(high.load()) * 4294967296.f + cast<float>(low.load());
                    result.root_pmf.store(1.f / trials);
                },
                [&] {
                    workspace.pending.write(workspace.pixel, workspace.pending.read(workspace.pixel) | 1u);
                    result.path.valid.store(false);
                });
        });
    });
    return result;
}

inline Bool owns(const GpuScene &scene, const GpuMaterials &materials, const ManifoldSeeds &seeds,
                 const PathState &path, const Surface &emitter, U seed) {
    Var<bool> result = false;
    if_(path.active.load() & (path.chain.count.load() > 0u), [&] {
        const Target target{emitter.position.load(), emitter.ng.load()};
        const auto traced = walk(scene, materials, path.receiver, target, path.direction.load(), path.chain,
                                 [](V3, V3, V3, const Hit &, bool) {});
        if_(traced.valid.load(), [&] {
            const Frame frame{target.normal};
            const auto a = dot3(frame.tangent.load(), traced.dpdu.load()),
                       b = dot3(frame.tangent.load(), traced.dpdv.load());
            const auto c = dot3(frame.bitangent.load(), traced.dpdu.load()),
                       d = dot3(frame.bitangent.load(), traced.dpdv.load());
            const auto scale_j = maximum(maximum(absolute(a), absolute(b)), maximum(absolute(c), absolute(d)));
            if_((scale_j > 0.f) & isfinite(scale_j), [&] {
                const auto det = (a / scale_j) * (d / scale_j) - (b / scale_j) * (c / scale_j);
                if_((det != 0.f) & isfinite(det), [&] {
                    Var<std::uint32_t> rng = seed;
                    result.store(probe(scene, materials, seeds, path.receiver, target, path.budget.load(), path.chain,
                                       path.direction.load(), det < 0.f, rng));
                });
            });
        });
    });
    return result.load();
}
} // namespace sowilo::gpu::sms
