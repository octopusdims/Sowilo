#pragma once

#include "integrator/medium_boundary.hpp"
#include "geometry/ray_offset.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"
#include "surface/mapping.hpp"
#include "surface/mapping_piece.hpp"
#include "integrator/ray_cone.hpp"

namespace sowilo::gpu::manifold {

inline constexpr unsigned max_chain_vertices = 8u;
enum class Event : unsigned { Transmission, Reflection };

// The discrete outer configuration is independent of root initialization and
// inverse waiting. A disabled configuration retains the exploratory proposal
// used by complementary PT allocation probes.
struct Configuration {
    runes::Array<std::uint32_t, max_chain_vertices> instances;
    Var<std::uint32_t> count = 0u, events = 0u, first_caster = 0u;
    Var<float> probability = 0.f;
    Var<bool> enabled = true;
};

struct OffsetNormals {
    runes::Array<runes::float3, max_chain_vertices> values;
    void store(const OffsetNormals &other) {
        for_(max_chain_vertices, [&](UInt i) { values.write(i, other.values.read(i)); });
    }
};

// A position-independent mixture keeps the sampled local normal fixed even
// when Newton changes the material point. Every upper-hemisphere normal has
// nonzero density; the physical anisotropic GGX is evaluated at the solution.
inline Float offset_normal_pdf(V3 h) {
    return (.25f * ggx_D(h, Float{.02f}) + .5f * ggx_D(h, Float{.2f}) + .25f * ggx_D(h, Float{1.f})) * extract<2>(h);
}

struct Chain {
    // Instance identity permits the solver to move across triangle seams.
    runes::Array<runes::uint2, max_chain_vertices> vertices;
    Var<std::uint32_t> count{0u};
    Var<bool> valid{false};
    bool rough{}, mapped{};
    runes::Array<runes::uint2, max_chain_vertices> pieces;
    runes::Array<runes::float4, max_chain_vertices> mapping_points;
    OffsetNormals offsets;
    Var<std::uint32_t> rough_mask{0u};
    void store(const Chain &other) {
        rough = other.rough;
        mapped = other.mapped;
        if (rough) offsets.store(other.offsets);
        rough_mask.store(other.rough_mask.load());
        count.store(other.count.load());
        valid.store(other.valid.load());
        for_(count.load(), [&](UInt i) {
            vertices.write(i, other.vertices.read(i));
            if (mapped) {
                pieces.write(i, other.pieces.read(i));
                mapping_points.write(i, other.mapping_points.read(i));
            }
        });
    }
};

inline Bool supported(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit,
                      const BsdfParameters &material, bool rough = false, bool mapped = false) {
    const auto index = scene.instance_materials->read(hit.instance_index);
    const auto kind = materials.kinds->read(index);
    const auto matched = (kind == material_tag(MaterialKind::Dielectric)) & (material.eta.load() == 1.f);
    Var<bool> result =
        ((kind == material_tag(MaterialKind::Conductor)) | (kind == material_tag(MaterialKind::Dielectric))) &
        ((material.alpha.load() == 0.f) | matched | Bool{rough});
    if (!mapped && has_feature(materials.features, SceneFeature::SurfaceMapping)) {
        const auto roots = materials.mapping_roots->read(index);
        result.store(result.load() & (extract<1>(roots) == 0u) & (extract<3>(roots) == 0u));
    }
    if (has_feature(materials.features, SceneFeature::Cutouts))
        result.store(result.load() & (extract<1>(materials.alpha_roots->read(hit.instance_index)) == 0u));
    if (!mapped && has_feature(materials.features, SceneFeature::TextureGraph))
        result.store(result.load() & ((extract<3>(materials.texture_roots->read(index)) == 0u) | matched));
    if (!mapped && has_feature(materials.features, SceneFeature::Anisotropic)) {
        const auto roots = materials.axis_roots->read(index);
        result.store(result.load() & (((extract<1>(roots) == 0u) & (extract<3>(roots) == 0u)) | matched));
    }
    if (rough && !mapped) {
        // Filtered caster textures need propagated ray cones. Keep those
        // paths on PT until that extension supplies the same BSDF footprint.
        if (has_feature(materials.features, SceneFeature::Checkers))
            result.store(result.load() &
                         ((material.alpha.load() == 0.f) | (materials.checker_indices->read(index) == ~0u)));
        if (has_feature(materials.features, SceneFeature::Images))
            result.store(result.load() &
                         ((material.alpha.load() == 0.f) | (materials.image_indices->read(index) == ~0u)));
        if (has_feature(materials.features, SceneFeature::TextureGraph))
            result.store(result.load() &
                         ((material.alpha.load() == 0.f) | (extract<1>(materials.texture_roots->read(index)) == 0u)));
    }
    return result.load();
}

inline Bool accepted_event(U event, const Scatter &sample) {
    return is_delta(sample) & (((event == static_cast<unsigned>(Event::Transmission)) & transmits(sample)) |
                               ((event == static_cast<unsigned>(Event::Reflection)) &
                                ((sample.flags.load() & static_cast<unsigned>(ScatterFlags::Reflection)) != 0u)));
}

struct Interaction {
    Surface surface{Float3{runes::float3{}},
                    Float3{runes::float3{}},
                    Float3{runes::float3{}},
                    Float3{runes::float3{}},
                    Float2{runes::float2{}},
                    Float{0.f},
                    Float{0.f}};
    BsdfParameters material{UInt{0u},  Float3{runes::float3{}}, Float3{runes::float3{}}, Float{0.f}, Float{1.f},
                            Float{0.f}};
    Var<float> eta{1.f};
    Var<std::uint32_t> event{static_cast<unsigned>(Event::Transmission)};
    Var<bool> supported{false}, null_boundary{false};
};

inline Surface unmapped_interaction(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit, V3 direction,
                                    bool rough, bool mapped, F width) {
    auto surface = surface_interaction(scene, hit, -direction, width,
                                       mapped || (rough && has_feature(materials.features, SceneFeature::Anisotropic)));
    if (scene.has_medium_interfaces) {
        const auto boundary = scene.instance_media->read(hit.instance_index);
        if_((extract<3>(boundary) & 1u) != 0u, [&] {
            surface.ng.store(boundary_normal(scene, hit));
            if_(dot3(surface.ns.load(), surface.ng.load()) < 0.f, [&] { surface.ns.store(-surface.ns.load()); });
        });
    }
    return surface;
}

inline Interaction interaction(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit, V3 direction,
                               bool rough = false, bool mapped = false, F width = Float{0.f}) {
    Interaction result;
    result.surface.store(unmapped_interaction(scene, materials, hit, direction, rough, mapped, width));
    if (scene.has_medium_interfaces) {
        const auto boundary = scene.instance_media->read(hit.instance_index);
        result.null_boundary.store((extract<3>(boundary) & 2u) != 0u);
    }
    if_(!result.null_boundary.load(), [&] {
        if (mapped) map_surface(materials, scene.instance_materials->read(hit.instance_index), result.surface);
        result.material.store(
            material_parameters(materials, scene.instance_materials->read(hit.instance_index), result.surface));
        if (scene.has_medium_interfaces) {
            const auto boundary = scene.instance_media->read(hit.instance_index);
            if_(((extract<3>(boundary) & 1u) != 0u) &
                    (result.material.kind.load() == material_tag(MaterialKind::Dielectric)),
                [&] { result.material.eta.store(bitcast<float>(extract<2>(boundary))); });
        }
        result.supported.store(supported(scene, materials, hit, result.material, rough, mapped));
        result.eta.store(result.material.eta.load());
        if_(dot3(result.surface.wo.load(), result.surface.ng.load()) < 0.f,
            [&] { result.eta.store(1.f / result.eta.load()); });
        if_(result.material.kind.load() == material_tag(MaterialKind::Conductor),
            [&] { result.event.store(static_cast<unsigned>(Event::Reflection)); });
    });
    return result;
}

inline Scatter sample_smooth(const Interaction &vertex) {
    auto result = null_scatter();
    if_else(
        vertex.material.kind.load() == material_tag(MaterialKind::Conductor),
        [&] { result.store(sample_smooth_conductor(vertex.material, vertex.surface)); },
        [&] {
            Var<float> component = 1.f;
            if_(vertex.event.load() == static_cast<unsigned>(Event::Reflection), [&] { component.store(0.f); });
            result.store(
                sample_smooth_dielectric(vertex.material, vertex.surface, component.load(), TransportMode::Radiance));
        });
    return result;
}

inline Bool rough_vertex(const Interaction &v) {
    return (v.material.alpha.load() > 0.f) &
           ((v.material.kind.load() != material_tag(MaterialKind::Dielectric)) | (v.material.eta.load() != 1.f));
}

inline UInt mapping_frame_piece(const Surface &surface, const BsdfParameters &material) {
    Var<std::uint32_t> flags = 0u;
    const auto frame = shading_frame(surface);
    if_(dot3(surface.ns.load(), surface.wo.load()) < 0.f, [&] { flags.store(1u); });
    const auto tangent = surface.dpdu.load() - scale(frame.normal, dot3(surface.dpdu.load(), frame.normal));
    if_else((material.alpha_v.load() >= 0.f) & (material.alpha_v.load() != material.alpha.load()) &
                (dot3(tangent, tangent) > 1e-20f),
            [&] { flags.store(flags.load() | 2u); },
            [&] { if_(absolute(extract<2>(frame.normal)) >= .9999f, [&] { flags.store(flags.load() | 4u); }); });
    return flags.load() | (surface.mapping_branch.load() << 3u);
}

inline Bool same_vertex_piece(const GpuMaterials &materials, U material, const Hit &hit, const Interaction &vertex,
                              const Chain &chain, U i) {
    if (!chain.mapped) return Bool{true};
    const auto piece = chain.pieces.read(i);
    return (hit.primitive_index == extract<0>(piece)) &
           (mapping_frame_piece(vertex.surface, vertex.material) == extract<1>(piece)) &
           same_mapping_piece(materials, material, chain.mapping_points.read(i), mapping_point(vertex.surface));
}

inline Float3 scattering_normal(const Interaction &vertex, const Chain &chain, U index) {
    Var<runes::float3> n = vertex.surface.ns.load();
    if (chain.rough) {
        n.store(shading_frame(vertex.surface).normal);
        if_(rough_vertex(vertex), [&] {
            n.store(
                normalized(microfacet_frame(vertex.surface, vertex.material).world(chain.offsets.values.read(index))));
        });
    }
    return n.load();
}

inline Scatter sample_conditioned(const Interaction &vertex, const Chain &chain, U index) {
    if (!chain.rough) return sample_smooth(vertex);
    auto result = null_scatter();
    if_else(
        !rough_vertex(vertex), [&] { result.store(sample_smooth(vertex)); },
        [&] {
            const auto h = chain.offsets.values.read(index);
            const auto wm = scattering_normal(vertex, chain, index);
            const auto om = dot3(vertex.surface.wo.load(), wm);
            if_(om > 0.f, [&] {
                Interaction conditioned;
                conditioned.surface.store(vertex.surface);
                conditioned.surface.ns.store(wm);
                conditioned.material.store(vertex.material);
                conditioned.event.store(vertex.event.load());
                const auto ideal = sample_smooth(conditioned);
                if_(accepted_event(vertex.event.load(), ideal), [&] {
                    const auto wi = ideal.wi.load();
                    Evaluation evaluation{Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
                    if_else(
                        vertex.material.kind.load() == material_tag(MaterialKind::Conductor),
                        [&] { evaluation.store(evaluate_conductor(vertex.material, vertex.surface, wi)); },
                        [&] { evaluation.store(evaluate_dielectric(vertex.material, vertex.surface, wi)); });
                    Var<float> jacobian = 1.f / (4.f * om);
                    if_(vertex.event.load() == static_cast<unsigned>(Event::Transmission), [&] {
                        const auto im = dot3(wi, wm), denominator = im + om / vertex.eta.load();
                        jacobian.store(absolute(im) / (denominator * denominator));
                    });
                    const auto density = offset_normal_pdf(h) * jacobian.load();
                    if_((density > 0.f) & isfinite(density) & (maximum_component(evaluation.f.load()) > 0.f), [&] {
                        result.store(ideal);
                        result.pdf.store(discrete_pdf(Float{1.f}));
                        result.weight.store(
                            scale(evaluation.f.load(), absolute(dot3(vertex.surface.ns.load(), wi)) / density));
                    });
                });
            });
        });
    return result;
}

// Bits are indexed by real scattering events (including conductors). Unused
// bits integrate out. Glass branches each have probability 1/2, independent of
// their physical Fresnel coefficient; impossible branches retain failure mass.
inline void select_event(Interaction &vertex, U mask, U index) {
    if_(vertex.material.kind.load() == material_tag(MaterialKind::Dielectric),
        [&] { vertex.event.store((mask >> index) & 1u); });
}

inline UInt event_mask(const Chain &chain) {
    Var<std::uint32_t> mask = 0u;
    for_(chain.count.load(), [&](UInt i) { mask.store(mask.load() | (extract<1>(chain.vertices.read(i)) << i)); });
    return mask.load();
}

inline Float event_probability(const GpuScene &scene, const GpuMaterials &materials, const Chain &chain) {
    Var<float> probability = 1.f;
    for_(chain.count.load(), [&](UInt i) {
        const auto material = scene.instance_materials->read(extract<0>(chain.vertices.read(i)));
        if_(materials.kinds->read(material) == material_tag(MaterialKind::Dielectric),
            [&] { probability.store(probability.load() * .5f); });
    });
    return probability.load();
}

inline Bool matches(const Chain &chain, U index, U instance, U event) {
    const auto vertex = chain.vertices.read(index);
    return (extract<0>(vertex) == instance) & (extract<1>(vertex) == event);
}

inline Bool same_topology(const Chain &a, const Chain &b) {
    Var<bool> result = a.valid.load() & b.valid.load() & (a.count.load() == b.count.load());
    if_(result.load(), [&] {
        for_(a.count.load(), [&](UInt index) {
            const auto vertex = a.vertices.read(index);
            if_(!matches(b, index, extract<0>(vertex), extract<1>(vertex)), [&] {
                result.store(false);
                break_();
            });
        });
    });
    return result.load();
}

inline Bool same_chain(const Chain &a, const Chain &b) {
    Var<bool> result = same_topology(a, b) & (a.rough_mask.load() == b.rough_mask.load());
    if (a.mapped && b.mapped)
        if_(result.load(), [&] {
            for_(a.count.load(), [&](UInt index) {
                if_((extract<0>(a.pieces.read(index)) != extract<0>(b.pieces.read(index))) |
                        (extract<1>(a.pieces.read(index)) != extract<1>(b.pieces.read(index))),
                    [&] {
                        result.store(false);
                        break_();
                    });
            });
        });
    return result.load();
}

// Capture the complete smooth chain without imposing an emitter plane. A
// reflecting seed may first travel away from the eventual light endpoint.
struct ChainHits {
    runes::Array<runes::uint2, max_chain_vertices> ids;
    runes::Array<runes::float2, max_chain_vertices> bary;
    Hit read(U i) const {
        const auto id = ids.read(i);
        return {Bool{true}, Float{0.f}, extract<0>(id), extract<1>(id), bary.read(i)};
    }
};
inline void trace_chain(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver, V3 seed,
                        U max_vertices, Chain &chain, U mask = UInt{0u}, ChainHits *hits = nullptr,
                        const Configuration *configuration = nullptr) {
    chain.count.store(0u);
    chain.rough_mask.store(0u);
    chain.valid.store(false);
    Var<runes::float3> direction = normalized(seed);
    Var<float> width = receiver.manifold_width.load(), spread = receiver.manifold_spread.load();
    Var<runes::float3> origin = offset_ray_origin(receiver.position.load(), receiver.ng.load(), direction.load(),
                                                  receiver.position_error.load());
    while_(
        [] { return Bool{true}; },
        [&] {
            if (configuration)
                if_(configuration->enabled.load() & (configuration->count.load() > 0u) &
                        (chain.count.load() == configuration->count.load()),
                    [&] {
                        chain.valid.store(true);
                        break_();
                    });
            const auto hit = trace_scene(scene, Ray{origin.load(), direction.load(), Float{0.f}, Float{ray_max}});
            if_(!hit.hit, [&] {
                chain.valid.store(chain.count.load() > 0u);
                break_();
            });
            if (chain.mapped) width.store(width.load() + hit.t * spread.load());
            auto vertex = interaction(scene, materials, hit, direction.load(), chain.rough, chain.mapped, width.load());
            const auto &surface = vertex.surface;
            if_(vertex.null_boundary.load(), [&] {
                origin.store(offset_ray_origin(surface.position.load(), surface.ng.load(), direction.load(),
                                               surface.position_error.load()));
                continue_();
            });
            if_(!vertex.supported.load(), [&] {
                chain.valid.store(chain.count.load() > 0u);
                break_();
            });
            if_((chain.count.load() == max_chain_vertices) | (chain.count.load() == max_vertices), [&] { break_(); });

            if (configuration)
                if_(configuration->enabled.load(), [&] {
                    if_(chain.count.load() >= configuration->count.load(), [&] { break_(); });
                    if_(hit.instance_index != configuration->instances.read(chain.count.load()), [&] { break_(); });
                });

            select_event(vertex, mask, chain.count.load());
            if (configuration)
                if_(configuration->enabled.load(),
                    [&] { vertex.event.store((configuration->events.load() >> chain.count.load()) & 1u); });
            const auto scattered = sample_conditioned(vertex, chain, chain.count.load());
            if_(!accepted_event(vertex.event.load(), scattered), [&] { break_(); });
            if (chain.mapped)
                advance_ray_cone(width, spread, surface, scattered.wi.load(), scattered.eta.load(),
                                 !rough_vertex(vertex), transmits(scattered),
                                 scattering_broadening(materials.features, vertex.material));
            chain.vertices.write(chain.count.load(), make_uint2(hit.instance_index, vertex.event.load()));
            if (chain.mapped) {
                chain.pieces.write(chain.count.load(),
                                   make_uint2(hit.primitive_index, mapping_frame_piece(surface, vertex.material)));
                chain.mapping_points.write(chain.count.load(), mapping_point(surface));
            }
            if (hits) {
                hits->ids.write(chain.count.load(), make_uint2(hit.instance_index, hit.primitive_index));
                hits->bary.write(chain.count.load(), hit.barycentrics);
            }
            if (chain.rough)
                if_(rough_vertex(vertex),
                    [&] { chain.rough_mask.store(chain.rough_mask.load() | (1u << chain.count.load())); });
            chain.count.store(chain.count.load() + (1u));
            direction.store(normalized(scattered.wi.load()));
            origin.store(offset_ray_origin(surface.position.load(), surface.ng.load(), direction.load(),
                                           surface.position_error.load()));
        });
    if (configuration)
        if_(configuration->enabled.load(),
            [&] { chain.valid.store(chain.valid.load() & (chain.count.load() == configuration->count.load())); });
}

} // namespace sowilo::gpu::manifold
