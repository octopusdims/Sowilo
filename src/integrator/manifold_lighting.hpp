#pragma once

#include "integrator/manifold.hpp"
#include "integrator/manifold_seeds.hpp"
#include "light/light_sampling.hpp"

namespace sowilo::gpu::manifold {

struct LightConnection {
    AreaSample light{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}}, area_pdf(Float{0.f}),
                     Bool{false}};
    Var<bool> directional{false};
    Connection path;
    Var<float> root_pmf{1.f};
};

inline LightConnection sample(const GpuScene &scene, const GpuMaterials &materials, const GpuLightSet &lights,
                              const GpuLightSampler &sampler, const ManifoldSeeds &seeds, const Surface &receiver,
                              U max_vertices, U selection, F u, F v, U seed_selection, U event_selection) {
    LightConnection result;
    if (!lights.area.count) return result;
    const auto selected = sample_light_source(sampler, receiver.position.load(), selection);
    const auto source = lights.references->read(selected.id);
    if_(extract<0>(source) == static_cast<unsigned>(LightKind::Area), [&] {
        result.light.store(sample_area(lights.area, scene, extract<1>(source), u, v));
        result.light.pdf.store(area_pdf(result.light.pdf.value.load() * selected.pmf));
        const Target target{result.light.position.load(), result.light.normal.load()};
        const auto selected_seed = select_uniform_light(seeds.count + 1u, seed_selection);
        result.path.store(solve(scene, materials, receiver, target, max_vertices,
                                seed_direction(seeds, scene, receiver.position.load(), target.position, selected_seed),
                                event_selection));
        result.path.valid.store(result.path.valid.load() &
                                (result.light.double_sided.load() |
                                 (dot3(result.light.normal.load(), -result.path.last_direction.load()) > 0.f)));
        if_(result.path.valid.load(), [&] {
            // Conditional on the event sequence, count k of N deterministic
            // seeds. Multiply by its event probability below; failed seeds and
            // impossible event branches keep their probability mass.
            Var<std::uint32_t> multiplicity = 0u;
            const auto mask = event_mask(result.path.chain);
            for_(0u, seeds.count + 1u, 1u, [&](UInt index) {
                if_else(
                    index == selected_seed, [&] { multiplicity.store(multiplicity.load() + (1u)); },
                    [&] {
                        const auto candidate =
                            solve(scene, materials, receiver, target, max_vertices,
                                  seed_direction(seeds, scene, receiver.position.load(), target.position, index), mask);
                        if_(same_root(candidate, result.path.chain, result.path.direction.load(),
                                      result.path.reversed.load()),
                            [&] { multiplicity.store(multiplicity.load() + (1u)); });
                    });
            });
            result.root_pmf.store(cast<float>(multiplicity.load()) / float(seeds.count + 1u) *
                                  event_probability(scene, materials, result.path.chain));
        });
    });
    return result;
}

inline Float3 incident_radiance(const GpuScene &scene, const GpuMaterials &materials, const GpuVolumes &volumes,
                                const Surface &receiver, const LightConnection &connection, Var<std::uint32_t> medium,
                                Var<std::uint32_t> volume_seed, Var<std::uint32_t> &invalid,
                                volume::TransmittanceMethod method, const volume::TransmittanceOptions &options) {
    Var<runes::float3> tr = runes::float3{1, 1, 1};
    Var<runes::float3> normal = receiver.ng.load(), error = receiver.position_error.load();
    Var<std::uint32_t> event_index = 0u;
    const auto &light = connection.light;
    const Target target{light.position.load(), light.normal.load(), connection.directional.load()};
    const auto traced = walk<false>(
        scene, materials, receiver, target, connection.path.direction.load(), connection.path.chain,
        [&](V3 from, V3 to, V3 direction, const Hit &hit, bool boundary) {
            Var<runes::float3> end_normal = light.normal.load(), end_error = light.position_error.load(),
                               traversal_error = light.traversal_error.load();
            if (boundary) {
                const auto surface = surface_interaction(scene, hit, -direction, Float{0.f});
                end_normal.store(surface.ng.load());
                end_error.store(surface.position_error.load());
                traversal_error.store(surface.traversal_error.load());
                if (scene.has_medium_interfaces) {
                    const auto flags = extract<3>(scene.instance_media->read(hit.instance_index));
                    if_((flags & 1u) != 0u, [&] { end_normal.store(boundary_normal(scene, hit)); });
                }
            }
            auto attenuate = [&](const Ray &shadow) {
                tr.store(tr.load() * connection_transmittance(scene, materials, volumes, shadow, Float{0.f}, Float{0.f},
                                                              UInt{0u}, sampling::pcg_step(volume_seed), medium.load(),
                                                              invalid, method, options));
            };
            auto finite_segment = [&] {
                attenuate(area_shadow_ray(from, normal.load(), to, end_normal.load(), direction, error.load(),
                                          end_error.load(), traversal_error.load()));
            };
            if (boundary)
                finite_segment();
            else
                if_else(
                    connection.directional.load(),
                    [&] {
                        attenuate(Ray{offset_ray_origin(from, normal.load(), direction, error.load()),
                                      Float3{direction}, Float{0.f}, Float{ray_max}});
                    },
                    finite_segment);
            if (boundary && scene.has_medium_interfaces) {
                const auto flags = extract<3>(scene.instance_media->read(hit.instance_index));
                const auto null_boundary = (flags & 2u) != 0u;
                Var<bool> transmission = null_boundary;
                if_(!null_boundary, [&] {
                    transmission.store(extract<1>(connection.path.chain.vertices.read(event_index.load())) ==
                                       static_cast<unsigned>(Event::Transmission));
                });
                if_(transmission.load(),
                    [&] { medium.store(medium_on_side(scene, hit, end_normal.load(), direction, medium.load())); });
                if_(!null_boundary, [&] { event_index.store(event_index.load() + 1u); });
            }
            normal.store(end_normal.load());
            error.store(end_error.load());
        });
    if_(!traced.valid.load(), [&] { tr.store(runes::float3{}); });
    return scale(tr.load() * light.radiance.load() * connection.path.weight.load(),
                 connection.path.geometry.load() / (light.pdf.value.load() * connection.root_pmf.load()));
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
    Var<runes::float3> direction = runes::float3{};
    Var<std::uint32_t> budget{0u};
    Chain chain;
    Var<bool> active{false};

    void store(const PathState &other) {
        receiver.store(other.receiver);
        direction.store(other.direction.load());
        budget.store(other.budget.load());
        chain.store(other.chain);
        active.store(other.active.load());
    }
    void start(const Surface &surface, V3 wi, U remaining, bool rough = false, bool mapped = false) {
        receiver.store(surface);
        direction.store(wi);
        budget.store(remaining);
        chain.count.store(0u);
        chain.valid.store(true);
        chain.rough = rough;
        chain.mapped = mapped;
        chain.rough_mask.store(0u);
        if (rough)
            for_(max_chain_vertices, [&](UInt i) { chain.offsets.values.write(i, Float3{runes::float3{0, 0, 1}}); });
        active.store(true);
    }
    void scatter(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit, const Surface &surface,
                 const BsdfParameters &material, const Scatter &sample, U remaining, bool rough = false,
                 bool mapped = false) {
        if (rough) {
            const auto eligible = supported(scene, materials, hit, material, true, mapped);
            const auto continuous = has_measure(sample.pdf.load(), PdfMeasure::SolidAngle);
            if_else(
                continuous & (!eligible | !active.load()),
                [&] { start(surface, normalized(sample.wi.load()), remaining, true, mapped); },
                [&] {
                    Var<std::uint32_t> event = static_cast<unsigned>(Event::Transmission);
                    if_((sample.flags.load() & static_cast<unsigned>(ScatterFlags::Reflection)) != 0u,
                        [&] { event.store(static_cast<unsigned>(Event::Reflection)); });
                    if_else(
                        active.load() & eligible & valid_scatter_pdf(sample) &
                            (chain.count.load() < max_chain_vertices),
                        [&] {
                            const auto i = chain.count.load();
                            chain.vertices.write(i, make_uint2(hit.instance_index, event.load()));
                            if (mapped) {
                                chain.pieces.write(
                                    i, make_uint2(hit.primitive_index, mapping_frame_piece(surface, material)));
                                chain.mapping_points.write(i, mapping_point(surface));
                            }
                            if_(continuous, [&] {
                                const auto frame = microfacet_frame(surface, material);
                                Var<float> eta = 1.f;
                                if_(event.load() == static_cast<unsigned>(Event::Transmission), [&] {
                                    eta.store(material.eta.load());
                                    if_(dot3(surface.wo.load(), surface.ng.load()) < 0.f,
                                        [&] { eta.store(1.f / eta.load()); });
                                });
                                Var<runes::float3> h =
                                    normalized(frame.local(surface.wo.load() + scale(sample.wi.load(), eta.load())));
                                if_(extract<2>(h.load()) < 0.f, [&] { h.store(-h.load()); });
                                chain.offsets.values.write(i, h.load());
                                chain.rough_mask.store(chain.rough_mask.load() | (1u << i));
                            });
                            chain.count.store(i + 1u);
                        },
                        [&] { active.store(false); });
                });
            return;
        }
        if_else(
            has_measure(sample.pdf.load(), PdfMeasure::SolidAngle),
            [&] { start(surface, normalized(sample.wi.load()), remaining); },
            [&] {
                Var<std::uint32_t> event = static_cast<unsigned>(Event::Transmission);
                if_((sample.flags.load() & static_cast<unsigned>(ScatterFlags::Reflection)) != 0u,
                    [&] { event.store(static_cast<unsigned>(Event::Reflection)); });
                if_else(
                    active.load() & accepted_event(event.load(), sample) & supported(scene, materials, hit, material) &
                        (chain.count.load() < max_chain_vertices),
                    [&] {
                        chain.vertices.write(chain.count.load(), make_uint2(hit.instance_index, event.load()));
                        chain.count.store(chain.count.load() + (1u));
                    },
                    [&] { active.store(false); });
            });
    }
    Bool owns(const GpuScene &scene, const GpuMaterials &materials, const ManifoldSeeds &seeds,
              const Surface &emitter) const {
        Var<bool> result = false;
        if_(active.load() & (chain.count.load() > 0u), [&] {
            const Target target{emitter.position.load(), emitter.ng.load()};
            const auto traced =
                walk(scene, materials, receiver, target, direction.load(), chain, [](V3, V3, V3, const Hit &, bool) {});
            if_(traced.valid.load(), [&] {
                const Frame frame{target.normal};
                const auto a = dot3(frame.tangent.load(), traced.dpdu.load()),
                           b = dot3(frame.tangent.load(), traced.dpdv.load());
                const auto c = dot3(frame.bitangent.load(), traced.dpdu.load()),
                           d = dot3(frame.bitangent.load(), traced.dpdv.load());
                const auto scale_j = maximum(maximum(absolute(a), absolute(b)), maximum(absolute(c), absolute(d)));
                if_((scale_j > 0.f) & isfinite(scale_j), [&] {
                    const auto determinant = (a / scale_j) * (d / scale_j) - (b / scale_j) * (c / scale_j);
                    if_((determinant != 0.f) & isfinite(determinant), [&] {
                        // Opposite sides of a fold have opposite Jacobian orientation.
                        const Bool reversed = determinant < 0.f;
                        for_(0u, seeds.count + 1u, 1u, [&](UInt index) {
                            const auto path = solve(
                                scene, materials, receiver, target, budget.load(),
                                seed_direction(seeds, scene, receiver.position.load(), emitter.position.load(), index),
                                event_mask(chain));
                            if_(same_root(path, chain, direction.load(), reversed), [&] {
                                result.store(true);
                                break_();
                            });
                        });
                    });
                });
            });
        });
        return result.load();
    }
};

} // namespace sowilo::gpu::manifold
