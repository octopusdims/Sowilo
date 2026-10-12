#pragma once

#include "integrator/manifold_lighting.hpp"
#include "integrator/sms_solver.hpp"
#include "integrator/sms_mapped_solver.hpp"
#include "integrator/manifold_configuration.hpp"

namespace sowilo::gpu::sms {
using namespace manifold;

// Three uint4 rows per job: {trial low, trial high, RNG, complete},
// {absolute sample, initialized, cached, global pixel}, {cached RGB bits, status}. Pixel lanes exclusively
// own their rows. Replaying a path resumes the inverse estimate, not its RNG.
inline constexpr unsigned job_rows = 3u;
inline constexpr unsigned mapped_tile_side = 32u;
inline constexpr unsigned mapped_tile_capacity = mapped_tile_side * mapped_tile_side;
inline constexpr unsigned mapped_samples_per_dispatch = 4u;
// Pending bits: 0 requests replay, 1 signals counter overflow, 2 marks an
// inverse wait (distinct from sample-prefix or URM scratch replay).
struct Workspace {
    BufferReadWrite<runes::uint4> jobs;
    BufferReadWrite<std::uint32_t> pending;
    UInt base, pixel, pending_pixel, sample;
    unsigned trial_batch{};
    bool enabled{}, cache_contributions{};
};

inline Float3 random_direction(const ManifoldSeeds &seeds, const GpuScene &scene, const GpuMaterials &materials,
                               const Surface &receiver_surface, const Target &target, Var<std::uint32_t> &rng,
                               const Configuration *configuration = nullptr) {
    const auto receiver = receiver_surface.position.load();
    const auto mixture = random(rng);
    const auto u = random(rng), v = random(rng);
    const auto z = 1.f - 2.f * u, radius = sqrt(maximum(0.f, 1.f - z * z));
    const auto phi = 6.283185307179586f * v;
    Var<runes::float3> direction = make_float3(radius * cos(phi), radius * sin(phi), z);
    Var<bool> guided = false;
    // Keep area/sphere exploration on at least 3/4 of trials. The
    // optional endpoint ray is another atom in that same IID distribution,
    // including when its first hit rejects guidance. Initial and inverse
    // trials condition the area branch on the same first caster; allocation
    // probes retain the global proposal. A failed Newton trial is not retried.
    if (seeds.dielectric)
        if_(random(rng) < .25f, [&] {
            Var<runes::float3> delta = target.position - receiver;
            Var<float> limit = sqrt(dot3(delta.load(), delta.load()));
            if_(target.directional, [&] {
                delta.store(target.normal);
                limit.store(ray_max);
            });
            if_(absolute_max(delta.load()) > 0.f, [&] {
                const auto proposed = normalized(delta.load());
                const auto origin = offset_ray_origin(receiver, receiver_surface.ng.load(), proposed,
                                                      receiver_surface.position_error.load());
                const auto hit = trace_scene(scene, Ray{origin, proposed, Float{0.f}, limit.load()});
                if_(hit.hit, [&] {
                    const auto kind = materials.kinds->read(scene.instance_materials->read(hit.instance_index));
                    if_((kind == material_tag(MaterialKind::Dielectric)) |
                            (kind == material_tag(MaterialKind::Conductor)),
                        [&] {
                            direction.store(proposed);
                            guided.store(true);
                        });
                });
            });
        });
    if (seeds.triangle_count) {
        if_(!guided.load() & (mixture < .75f), [&] {
            const auto selection = random(rng);
            Var<std::uint32_t> lo = 0u, hi = seeds.triangle_count - 1u;
            if (configuration && seeds.caster_count)
                if_(configuration->enabled.load(), [&] {
                    const auto range = seeds.caster_triangles->read(configuration->first_caster.load());
                    lo.store(extract<0>(range));
                    hi.store(extract<1>(range) - 1u);
                });
            while_([&] { return lo.load() < hi.load(); },
                   [&] {
                       const auto mid = lo.load() + (hi.load() - lo.load()) / 2u;
                       Var<float> cdf = seeds.triangle_cdf->read(mid);
                       if (configuration && seeds.caster_count)
                           if_(configuration->enabled.load(), [&] { cdf.store(seeds.caster_triangle_cdf->read(mid)); });
                       if_else(selection < cdf.load(), [&] { hi.store(mid); }, [&] { lo.store(mid + 1u); });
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
                              const Surface &receiver, const Target &target, U budget, Var<std::uint32_t> &rng,
                              const OffsetNormals *offsets = nullptr, const Configuration *configuration = nullptr,
                              U phase = UInt{3u}, const Chain *required_chain = nullptr,
                              Bool filter_topology = Bool{true}) {
    if (scene.execution_counters) scene.execution_counters->add(8u + phase);
    const auto direction = random_direction(seeds, scene, materials, receiver, target, rng, configuration);
    const auto events = sampling::pcg_step(rng);
    auto result = seeds.mapped ? sms_mapped_solver::solve(scene, materials, receiver, target, budget, direction, events,
                                                          offsets, configuration, required_chain, filter_topology)
                               : sms_solver::solve(scene, materials, receiver, target, budget, direction, events,
                                                   offsets, configuration, required_chain, filter_topology);
    if (scene.execution_counters)
        if_else(
            result.valid.load(), [&] { scene.execution_counters->add(UInt{7u}); },
            [&] { scene.execution_counters->add(1u + result.failure.load()); });
    return result;
}

inline Bool same_sample_root(const GpuScene &scene, const GpuMaterials &materials, const Connection &candidate,
                             const Chain &chain, V3 direction, const Bool &reversed) {
    Var<bool> same = same_root(candidate, chain, direction, reversed);
    if (scene.execution_counters) scene.execution_counters->add(UInt{13u});
    if (chain.mapped)
        if_(same.load(), [&] {
            for_(chain.count.load(), [&](UInt i) {
                const auto material = scene.instance_materials->read(extract<0>(chain.vertices.read(i)));
                same.store(same.load() & same_mapping_piece(materials, material, candidate.chain.mapping_points.read(i),
                                                            chain.mapping_points.read(i)));
            });
        });
    if (scene.execution_counters) if_(same.load(), [&] { scene.execution_counters->add(UInt{12u}); });
    return same.load();
}

// Both estimators use the same independent allocation experiment, stopping at
// its first hit. Smooth chains need repeated probes to transfer rare caustics
// out of PT; rough/mapped chains retain the cheaper one-probe policy. The
// weights are complementary Bernoulli outcomes, never estimated MIS PDFs.
// This finite allocation experiment does not limit inverse-probability waiting.
inline UInt allocation_probe_count(const Chain &chain) {
    return UInt{chain.rough || chain.mapped ? sms_rough_allocation_probes : sms_smooth_allocation_probes};
}

// A solved constraint can still connect through an opaque obstacle (including
// an omitted exit from a closed dielectric). Such a path contributes exactly
// zero. Check the same offset segments as incident_radiance before spending
// allocation/inverse trials; never apply this test to the IID root trials.
// Null interfaces and cutouts need their ordinary transmittance traversal.
inline Bool unoccluded_connection(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver,
                                  const LightConnection &connection) {
    if (scene.has_medium_interfaces || has_feature(materials.features, SceneFeature::Cutouts)) return Bool{true};
    Var<bool> visible = true;
    Var<runes::float3> normal = receiver.ng.load(), error = receiver.position_error.load();
    const auto &light = connection.light;
    const Target target{light.position.load(), light.normal.load(), connection.directional.load()};
    const auto traced =
        walk<false>(scene, materials, receiver, target, connection.path.direction.load(), connection.path.chain,
                    [&](V3 from, V3 to, V3 direction, const Hit &hit, bool boundary) {
                        Var<runes::float3> end_normal = light.normal.load(), end_error = light.position_error.load(),
                                           traversal_error = light.traversal_error.load();
                        if (boundary) {
                            const auto surface = surface_interaction(scene, hit, -direction, Float{0.f});
                            end_normal.store(surface.ng.load());
                            end_error.store(surface.position_error.load());
                            traversal_error.store(surface.traversal_error.load());
                        }
                        if_(visible.load(), [&] {
                            auto finite_segment = [&] {
                                visible.store(!occluded_scene(
                                    scene, area_shadow_ray(from, normal.load(), to, end_normal.load(), direction,
                                                           error.load(), end_error.load(), traversal_error.load())));
                            };
                            if (boundary)
                                finite_segment();
                            else
                                if_else(
                                    connection.directional.load(),
                                    [&] {
                                        visible.store(!occluded_scene(
                                            scene, Ray{offset_ray_origin(from, normal.load(), direction, error.load()),
                                                       Float3{direction}, Float{0.f}, Float{ray_max}}));
                                    },
                                    finite_segment);
                        });
                        normal.store(end_normal.load());
                        error.store(end_error.load());
                    });
    return visible.load() & traced.valid.load();
}

// One recorded solve site for all three independent streams. Sharing it avoids
// expanding the geometry/texture/Jacobian program three times in this kernel.
// The phase changes work organization, not the IID trial distribution.
inline void queued_root_sample(const GpuScene &scene, const GpuMaterials &materials, const ManifoldSeeds &seeds,
                               const Surface &receiver, const Target &target, U budget, U initial_seed, U gate_seed,
                               U inverse_seed, const OffsetNormals *offsets, const Workspace &workspace, U event,
                               Bool delta, Configuration &configuration, LightConnection &result) {
    const auto row = job_rows * (workspace.base + event);
    const auto key = workspace.jobs.read(row + 1u);
    Var<std::uint32_t> low = 0u, high = 0u, inverse_rng = inverse_seed, complete = 0u;
    if_((extract<1>(key) != 0u) & (extract<0>(key) == workspace.sample) & (extract<3>(key) == workspace.pixel), [&] {
        const auto saved = workspace.jobs.read(row);
        low.store(extract<0>(saved));
        high.store(extract<1>(saved));
        inverse_rng.store(extract<2>(saved));
        complete.store(extract<3>(saved));
    });
    Var<std::uint32_t> phase = 0u, gate_trials = 0u, inverse_trials = 0u, rng = initial_seed;
    while_([] { return Bool{true}; },
           [&] {
               if_((phase.load() == 2u) & ((complete.load() != 0u) | (inverse_trials.load() == workspace.trial_batch)),
                   [&] { break_(); });
               configuration.enabled.store(phase.load() != 1u);
               const auto candidate = sample_root(scene, materials, seeds, receiver, target, budget, rng, offsets,
                                                  &configuration, phase.load(), &result.path.chain, phase.load() == 1u);
               if_(phase.load() == 0u, [&] {
                   result.path.store(candidate);
                   result.path.valid.store(
                       result.path.valid.load() &
                       (result.light.double_sided.load() |
                        (dot3(result.light.normal.load(), -result.path.last_direction.load()) > 0.f)));
                   if_(!result.path.valid.load(), [&] { break_(); });
                   if (!seeds.rough && !seeds.mapped) {
                       result.path.valid.store(unoccluded_connection(scene, materials, receiver, result));
                       if_(!result.path.valid.load(), [&] { break_(); });
                   }
                   const auto pt_supported =
                       !delta |
                       (((result.path.chain.rough_mask.load() >> (result.path.chain.count.load() - 1u)) & 1u) != 0u);
                   if_else(
                       pt_supported,
                       [&] {
                           phase.store(1u);
                           rng.store(gate_seed);
                       },
                       [&] {
                           phase.store(2u);
                           rng.store(inverse_rng.load());
                       });
                   continue_();
               });
               const auto matched = same_sample_root(scene, materials, candidate, result.path.chain,
                                                     result.path.direction.load(), result.path.reversed.load());
               if_(phase.load() == 1u, [&] {
                   gate_trials.store(gate_trials.load() + 1u);
                   if_(matched, [&] {
                       phase.store(2u);
                       rng.store(inverse_rng.load());
                       continue_();
                   });
                   if_(gate_trials.load() == allocation_probe_count(result.path.chain), [&] {
                       result.path.valid.store(false);
                       break_();
                   });
                   continue_();
               });
               inverse_rng.store(rng.load());
               inverse_trials.store(inverse_trials.load() + 1u);
               low.store(low.load() + 1u);
               if_(low.load() == 0u, [&] {
                   high.store(high.load() + 1u);
                   if_(high.load() == 0u, [&] {
                       workspace.pending.write(workspace.pending_pixel,
                                               workspace.pending.read(workspace.pending_pixel) | 2u);
                       break_();
                   });
               });
               if_(matched, [&] { complete.store(1u); });
           });
    if_((phase.load() == 2u) & result.path.valid.load(), [&] {
        workspace.jobs.write(row, make_uint4(low.load(), high.load(), inverse_rng.load(), complete.load()));
        workspace.jobs.write(row + 1u, make_uint4(workspace.sample, UInt{1u}, UInt{0u}, workspace.pixel));
        if_else(
            complete.load() != 0u,
            [&] {
                const auto trials = cast<float>(high.load()) * 4294967296.f + cast<float>(low.load());
                result.root_pmf.store(configuration.probability.load() / trials);
            },
            [&] {
                workspace.pending.write(workspace.pending_pixel, workspace.pending.read(workspace.pending_pixel) | 5u);
                result.path.valid.store(false);
            });
    });
}

inline LightConnection sample(const GpuScene &scene, const GpuMaterials &materials, const GpuLightSet &lights,
                              const GpuLightSampler &light_sampler, const ManifoldSeeds &seeds, const Surface &receiver,
                              U budget, U selection, F index, F u, F v, U initial_seed, U gate_seed, U inverse_seed,
                              const Workspace &workspace, U event, U offset_seed, U configuration_seed) {
    LightConnection result;
    if (!lights.count) return result;
    const auto endpoint =
        sample_finite_light_endpoint(lights, light_sampler, scene, receiver.position.load(), selection, u, v);
    Var<bool> valid = endpoint.valid.load();
    Var<bool> delta = endpoint.source_kind.load() == static_cast<unsigned>(LightKind::Analytic);
    result.light.position.store(endpoint.position.load());
    result.light.normal.store(endpoint.normal.load());
    result.light.radiance.store(endpoint.radiance.load());
    result.light.pdf.store(area_pdf(endpoint.source_pmf.load() * endpoint.conditional_area_pdf.value.load()));
    result.light.double_sided.store(endpoint.double_sided.load());
    result.light.position_error.store(endpoint.position_error.load());
    result.light.traversal_error.store(endpoint.traversal_error.load());
    if_(delta.load(), [&] {
        result.light.pdf.store(discrete_pdf(endpoint.source_pmf.load()));
        result.light.double_sided.store(true);
        if_else(
            endpoint.analytic_kind.load() == float(AnalyticLightKind::Directional),
            [&] {
                valid.store(true);
                result.directional.store(true);
                result.light.normal.store(-endpoint.spot_direction.load());
            },
            [&] {
                const auto d = receiver.position.load() - endpoint.position.load();
                valid.store(absolute_max(d) > 0.f);
                if_(valid.load(), [&] { result.light.normal.store(normalized(d)); });
            });
    });
    if (lights.environment.enabled)
        if_(endpoint.source_kind.load() == static_cast<unsigned>(LightKind::Environment), [&] {
            const auto environment = environment_sample(lights.environment, index, u, v);
            valid.store(environment.pdf.value > 0.f);
            result.directional.store(true);
            result.light.normal.store(environment.wi);
            result.light.radiance.store(environment.radiance);
            result.light.pdf.store(solid_angle_pdf(endpoint.source_pmf.load() * environment.pdf.value));
            result.light.double_sided.store(true);
        });
    if_(valid.load(), [&] {
        const Target target{result.light.position.load(), result.light.normal.load(), result.directional.load()};
        auto configuration = sample_configuration(scene, materials, seeds, budget, configuration_seed);
        OffsetNormals offsets;
        if (seeds.rough) {
            Var<std::uint32_t> rng = offset_seed;
            for_(max_chain_vertices, [&](UInt i) {
                const auto choice = random(rng), u = random(rng), v = random(rng);
                Var<float> alpha = 1.f;
                // Binary fractions retain exact mixture masses in unit_float.
                if_(choice < .75f, [&] { alpha.store(.2f); });
                if_(choice < .25f, [&] { alpha.store(.02f); });
                const auto r = alpha.load() * sqrt(u / (1.f - u));
                const auto phi = 2.f * pi * v;
                offsets.values.write(i, normalized(make_float3(r * cos(phi), r * sin(phi), Float{1.f})));
            });
        }
        queued_root_sample(scene, materials, seeds, receiver, target, budget, initial_seed, gate_seed, inverse_seed,
                           seeds.rough ? &offsets : nullptr, workspace, event, delta.load(), configuration, result);
        if_(result.path.valid.load() & delta.load() & !result.directional.load(), [&] {
            // Fixed-position intensity uses a plane-perpendicular solid angle,
            // removing the arbitrary constraint plane's projected cosine.
            const auto cosine = absolute(dot3(result.light.normal.load(), result.path.last_direction.load()));
            result.path.geometry.store(result.path.geometry.load() / cosine);
            if_(endpoint.analytic_kind.load() == float(AnalyticLightKind::Spot), [&] {
                const auto c = dot3(-result.path.last_direction.load(), endpoint.spot_direction.load());
                Var<float> falloff = 0.f;
                if_else(
                    endpoint.spot_inner_cos.load() == endpoint.spot_outer_cos.load(),
                    [&] { if_(c >= endpoint.spot_outer_cos.load(), [&] { falloff.store(1.f); }); },
                    [&] {
                        const auto t = clamp((c - endpoint.spot_outer_cos.load()) /
                                                 (endpoint.spot_inner_cos.load() - endpoint.spot_outer_cos.load()),
                                             0.f, 1.f);
                        falloff.store(t * t * t * t);
                    });
                result.light.radiance.store(scale(result.light.radiance.load(), falloff.load()));
            });
        });
    });
    return result;
}

inline Bool owns(const GpuScene &scene, const GpuMaterials &materials, const ManifoldSeeds &seeds,
                 const PathState &path, const Target &target, U seed) {
    Var<bool> result = false;
    if_(path.active.load() & (path.chain.count.load() > 0u), [&] {
        Var<std::uint32_t> rng = seed;
        for_(allocation_probe_count(path.chain), [&](UInt) {
            const auto candidate =
                sample_root(scene, materials, seeds, path.receiver, target, path.budget.load(), rng,
                            path.chain.rough ? &path.chain.offsets : nullptr, nullptr, UInt{3u}, &path.chain);
            // Most probes fail or land on a different root. Reconstruct the
            // PT transfer Jacobian only when direction and topology match;
            // its orientation still participates in the final root test.
            if_(same_root(candidate, path.chain, path.direction.load(), candidate.reversed.load()), [&] {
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
                            result.store(same_sample_root(scene, materials, candidate, path.chain,
                                                          path.direction.load(), det < 0.f));
                        });
                    });
                });
            });
            if_(result.load(), [&] { break_(); });
        });
    });
    return result.load();
}
} // namespace sowilo::gpu::sms
