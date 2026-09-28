#pragma once

#include "integrator/manifold.hpp"
#include "integrator/manifold_seeds.hpp"
#include "light/light_sampling.hpp"

namespace sowilo::gpu::manifold {

struct LightConnection {
    AreaSample light{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}}, area_pdf(Float{0.f}),
                     Bool{false}};
    Connection path;
    Float root_pmf{1.f};
};

inline LightConnection sample(const GpuScene &scene, const GpuMaterials &materials, const GpuLightSet &lights,
                              const GpuLightSampler &sampler, const ManifoldSeeds &seeds, const Surface &receiver,
                              U max_vertices, U selection, F u, F v, U seed_selection) {
    LightConnection result;
    if (!lights.area.count) return result;
    const auto selected = sample_light_source(sampler, receiver.position, selection);
    const auto source = lights.references->read(selected.id);
    if_(extract<0>(source) == static_cast<unsigned>(LightKind::Area), [&] {
        result.light = sample_area(lights.area, scene, extract<1>(source), u, v);
        result.light.pdf = area_pdf(result.light.pdf.value * selected.pmf);
        const Target target{result.light.position, result.light.normal};
        const auto selected_seed = select_uniform_light(seeds.count + 1u, seed_selection);
        result.path = solve(scene, materials, receiver, target, max_vertices,
                            seed_direction(seeds, scene, receiver.position, target.position, selected_seed));
        result.path.valid = result.path.valid & (result.light.double_sided |
                                                 (dot3(result.light.normal, -result.path.last_direction) > 0.f));
        if_(result.path.valid, [&] {
            // A root reached by k of N equally likely deterministic seeds has
            // probability k/N. Failed seeds keep their probability mass.
            UInt multiplicity = 0u;
            for_(0u, seeds.count + 1u, 1u, [&](UInt index) {
                if_else(
                    index == selected_seed, [&] { multiplicity += 1u; },
                    [&] {
                        const auto candidate =
                            solve(scene, materials, receiver, target, max_vertices,
                                  seed_direction(seeds, scene, receiver.position, target.position, index));
                        if_(same_root(candidate, result.path.chain, result.path.direction, result.path.reversed),
                            [&] { multiplicity += 1u; });
                    });
            });
            result.root_pmf = cast<float>(multiplicity) / float(seeds.count + 1u);
        });
    });
    return result;
}

inline Float3 incident_radiance(const GpuScene &scene, const GpuMaterials &materials, const GpuVolumes &volumes,
                                const Surface &receiver, const LightConnection &connection, UInt medium,
                                UInt volume_seed, UInt &invalid, volume::TransmittanceMethod method,
                                const volume::TransmittanceOptions &options) {
    Float3 tr = runes::float3{1, 1, 1};
    Float3 normal = receiver.ng, error = receiver.position_error;
    const auto &light = connection.light;
    const Target target{light.position, light.normal};
    const auto traced =
        walk(scene, materials, receiver, target, connection.path.direction, connection.path.chain,
             [&](V3 from, V3 to, V3 direction, const Hit &hit, bool boundary) {
                 Float3 end_normal = light.normal, end_error = light.position_error,
                        traversal_error = light.traversal_error;
                 if (boundary) {
                     const auto surface = surface_interaction(scene, hit, -direction, Float{0.f});
                     end_normal = surface.ng;
                     end_error = surface.position_error;
                     traversal_error = surface.traversal_error;
                     if (scene.has_medium_interfaces) {
                         const auto flags = extract<3>(scene.instance_media->read(hit.instance_index));
                         if_((flags & 1u) != 0u, [&] { end_normal = boundary_normal(scene, hit); });
                     }
                 }
                 const auto shadow =
                     area_shadow_ray(from, normal, to, end_normal, direction, error, end_error, traversal_error);
                 tr = tr * connection_transmittance(scene, materials, volumes, shadow, Float{0.f}, Float{0.f}, UInt{0u},
                                                    sampling::pcg_step(volume_seed), medium, invalid, method, options);
                 if (boundary && scene.has_medium_interfaces) {
                     const auto material = scene.instance_materials->read(hit.instance_index);
                     if_(materials.kinds->read(material) != static_cast<unsigned>(MaterialKind::Conductor),
                         [&] { medium = medium_on_side(scene, hit, end_normal, direction, medium); });
                 }
                 normal = end_normal;
                 error = end_error;
             });
    if_(!traced.valid, [&] { tr = runes::float3{}; });
    return scale(tr * light.radiance * connection.path.weight,
                 connection.path.geometry / (light.pdf.value * connection.root_pmf));
}

// MNEE owns the union of the seed bank's roots. Ordinary path tracing retains
// every other root and every failed/unsupported connection. Only the terminal
// emitter term is partitioned; neither throughput nor volume emission is removed.
struct PathState {
    Surface receiver{Float3{runes::float3{}},
                     Float3{runes::float3{}},
                     Float3{runes::float3{}},
                     Float3{runes::float3{}},
                     Float2{runes::float2{}},
                     Float{0.f},
                     Float{0.f}};
    Float3 direction = runes::float3{};
    UInt budget{0u};
    Chain chain;
    Bool active{false};

    void start(const Surface &surface, V3 wi, U remaining) {
        receiver = surface;
        direction = wi;
        budget = remaining;
        chain.count = 0u;
        chain.valid = true;
        active = true;
    }
    void scatter(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit, const Surface &surface,
                 const BsdfParameters &material, const Scatter &sample, U remaining) {
        if_else(
            has_measure(sample.pdf, PdfMeasure::SolidAngle), [&] { start(surface, normalized(sample.wi), remaining); },
            [&] {
                UInt event = static_cast<unsigned>(Event::Transmission);
                if_(material.kind == static_cast<unsigned>(MaterialKind::Conductor),
                    [&] { event = static_cast<unsigned>(Event::Reflection); });
                if_else(
                    active & accepted_event(event, sample) & supported(scene, materials, hit, material) &
                        (chain.count < max_chain_vertices),
                    [&] {
                        chain.vertices.write(chain.count, make_uint2(hit.instance_index, event));
                        chain.count += 1u;
                    },
                    [&] { active = false; });
            });
    }
    Bool owns(const GpuScene &scene, const GpuMaterials &materials, const ManifoldSeeds &seeds,
              const Surface &emitter) const {
        Bool result = false;
        if_(active & (chain.count > 0u), [&] {
            const Target target{emitter.position, emitter.ng};
            const auto traced =
                walk(scene, materials, receiver, target, direction, chain, [](V3, V3, V3, const Hit &, bool) {});
            if_(traced.valid, [&] {
                const Frame frame{target.normal};
                const auto a = dot3(frame.tangent, traced.dpdu), b = dot3(frame.tangent, traced.dpdv);
                const auto c = dot3(frame.bitangent, traced.dpdu), d = dot3(frame.bitangent, traced.dpdv);
                const auto scale_j = maximum(maximum(absolute(a), absolute(b)), maximum(absolute(c), absolute(d)));
                if_((scale_j > 0.f) & isfinite(scale_j), [&] {
                    const auto determinant = (a / scale_j) * (d / scale_j) - (b / scale_j) * (c / scale_j);
                    if_((determinant != 0.f) & isfinite(determinant), [&] {
                        // Opposite sides of a fold have opposite Jacobian orientation.
                        const Bool reversed = determinant < 0.f;
                        for_(0u, seeds.count + 1u, 1u, [&](UInt index) {
                            const auto path =
                                solve(scene, materials, receiver, target, budget,
                                      seed_direction(seeds, scene, receiver.position, emitter.position, index));
                            if_(same_root(path, chain, direction, reversed), [&] {
                                result = true;
                                break_();
                            });
                        });
                    });
                });
            });
        });
        return result;
    }
};

} // namespace sowilo::gpu::manifold
