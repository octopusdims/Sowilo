#pragma once

#include "integrator/medium_boundary.hpp"
#include "geometry/ray_offset.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"

namespace sowilo::gpu::manifold {

inline constexpr unsigned max_chain_vertices = 8u;
enum class Event : unsigned { Transmission, Reflection };

struct Chain {
    // Instance identity permits the solver to move across triangle seams.
    runes::Array<runes::uint2, max_chain_vertices> vertices;
    Var<std::uint32_t> count{0u};
    Var<bool> valid{false};
    void store(const Chain &other) {
        count.store(other.count.load());
        valid.store(other.valid.load());
        for_(count.load(), [&](UInt i) { vertices.write(i, other.vertices.read(i)); });
    }
};

inline Bool supported(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit,
                      const BsdfParameters &material) {
    const auto index = scene.instance_materials->read(hit.instance_index);
    const auto kind = materials.kinds->read(index);
    const auto matched = (kind == material_tag(MaterialKind::Dielectric)) & (material.eta.load() == 1.f);
    Var<bool> result =
        ((kind == material_tag(MaterialKind::Conductor)) | (kind == material_tag(MaterialKind::Dielectric))) &
        ((material.alpha.load() == 0.f) | matched);
    if (has_feature(materials.features, SceneFeature::SurfaceMapping)) {
        const auto roots = materials.mapping_roots->read(index);
        result.store(result.load() & (extract<1>(roots) == 0u) & (extract<3>(roots) == 0u));
    }
    if (has_feature(materials.features, SceneFeature::Cutouts))
        result.store(result.load() & (extract<1>(materials.alpha_roots->read(hit.instance_index)) == 0u));
    if (has_feature(materials.features, SceneFeature::TextureGraph))
        result.store(result.load() & ((extract<3>(materials.texture_roots->read(index)) == 0u) | matched));
    if (has_feature(materials.features, SceneFeature::Anisotropic)) {
        const auto roots = materials.axis_roots->read(index);
        result.store(result.load() & (((extract<1>(roots) == 0u) & (extract<3>(roots) == 0u)) | matched));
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

inline Interaction interaction(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit, V3 direction) {
    Interaction result;
    result.surface.store(surface_interaction(scene, hit, -direction, Float{0.f}));
    if (scene.has_medium_interfaces) {
        const auto boundary = scene.instance_media->read(hit.instance_index);
        if_((extract<3>(boundary) & 1u) != 0u, [&] {
            result.surface.ng.store(boundary_normal(scene, hit));
            if_(dot3(result.surface.ns.load(), result.surface.ng.load()) < 0.f,
                [&] { result.surface.ns.store(-result.surface.ns.load()); });
        });
        result.null_boundary.store((extract<3>(boundary) & 2u) != 0u);
    }
    if_(!result.null_boundary.load(), [&] {
        result.material.store(
            material_parameters(materials, scene.instance_materials->read(hit.instance_index), result.surface));
        if (scene.has_medium_interfaces) {
            const auto boundary = scene.instance_media->read(hit.instance_index);
            if_((extract<3>(boundary) & 1u) != 0u,
                [&] { result.material.eta.store(bitcast<float>(extract<2>(boundary))); });
        }
        result.supported.store(supported(scene, materials, hit, result.material));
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

inline Bool same_chain(const Chain &a, const Chain &b) {
    Var<bool> result = a.valid.load() & b.valid.load() & (a.count.load() == b.count.load());
    if_(result.load(), [&] {
        for_(0u, a.count.load(), 1u, [&](UInt index) {
            const auto vertex = a.vertices.read(index);
            if_(!matches(b, index, extract<0>(vertex), extract<1>(vertex)), [&] {
                result.store(false);
                break_();
            });
        });
    });
    return result.load();
}

// Capture the complete smooth chain without imposing an emitter plane. A
// reflecting seed may first travel away from the eventual light endpoint.
inline void trace_chain(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver, V3 seed,
                        U max_vertices, Chain &chain, U mask = UInt{0u}) {
    chain.count.store(0u);
    chain.valid.store(false);
    Var<runes::float3> direction = normalized(seed);
    Var<runes::float3> origin = offset_ray_origin(receiver.position.load(), receiver.ng.load(), direction.load(),
                                                  receiver.position_error.load());
    while_([] { return Bool{true}; },
           [&] {
               const auto hit = trace_scene(scene, Ray{origin.load(), direction.load(), Float{0.f}, Float{ray_max}});
               if_(!hit.hit, [&] {
                   chain.valid.store(chain.count.load() > 0u);
                   break_();
               });
               auto vertex = interaction(scene, materials, hit, direction.load());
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
               if_((chain.count.load() == max_chain_vertices) | (chain.count.load() == max_vertices),
                   [&] { break_(); });

               select_event(vertex, mask, chain.count.load());
               const auto scattered = sample_smooth(vertex);
               if_(!accepted_event(vertex.event.load(), scattered), [&] { break_(); });
               chain.vertices.write(chain.count.load(), make_uint2(hit.instance_index, vertex.event.load()));
               chain.count.store(chain.count.load() + (1u));
               direction.store(normalized(scattered.wi.load()));
               origin.store(offset_ray_origin(surface.position.load(), surface.ng.load(), direction.load(),
                                              surface.position_error.load()));
           });
}

} // namespace sowilo::gpu::manifold
