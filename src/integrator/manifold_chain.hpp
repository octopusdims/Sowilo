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
    UInt count{0u};
    Bool valid{false};
};

inline Bool supported(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit,
                      const BsdfParameters &material) {
    const auto index = scene.instance_materials->read(hit.instance_index);
    const auto kind = materials.kinds->read(index);
    const auto matched = (kind == static_cast<unsigned>(MaterialKind::Dielectric)) & (material.eta == 1.f);
    Bool result = ((kind == static_cast<unsigned>(MaterialKind::Conductor)) |
                   (kind == static_cast<unsigned>(MaterialKind::Dielectric))) &
                  ((material.alpha == 0.f) | matched);
    if (has_feature(materials.features, SceneFeature::SurfaceMapping)) {
        const auto roots = materials.mapping_roots->read(index);
        result = result & (extract<1>(roots) == 0u) & (extract<3>(roots) == 0u);
    }
    if (has_feature(materials.features, SceneFeature::Cutouts))
        result = result & (extract<1>(materials.alpha_roots->read(hit.instance_index)) == 0u);
    if (has_feature(materials.features, SceneFeature::TextureGraph))
        result = result & ((extract<3>(materials.texture_roots->read(index)) == 0u) | matched);
    if (has_feature(materials.features, SceneFeature::Anisotropic)) {
        const auto roots = materials.axis_roots->read(index);
        result = result & (((extract<1>(roots) == 0u) & (extract<3>(roots) == 0u)) | matched);
    }
    return result;
}

inline Bool accepted_event(U event, const Scatter &sample) {
    return is_delta(sample) & (((event == static_cast<unsigned>(Event::Transmission)) & transmits(sample)) |
                               ((event == static_cast<unsigned>(Event::Reflection)) &
                                ((sample.flags & static_cast<unsigned>(ScatterFlags::Reflection)) != 0u)));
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
    Float eta{1.f};
    UInt event{static_cast<unsigned>(Event::Transmission)};
    Bool supported{false}, null_boundary{false};
};

inline Interaction interaction(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit, V3 direction) {
    Interaction result;
    result.surface = surface_interaction(scene, hit, -direction, Float{0.f});
    if (scene.has_medium_interfaces) {
        const auto boundary = scene.instance_media->read(hit.instance_index);
        if_((extract<3>(boundary) & 1u) != 0u, [&] {
            result.surface.ng = boundary_normal(scene, hit);
            if_(dot3(result.surface.ns, result.surface.ng) < 0.f, [&] { result.surface.ns = -result.surface.ns; });
        });
        result.null_boundary = (extract<3>(boundary) & 2u) != 0u;
    }
    if_(!result.null_boundary, [&] {
        result.material =
            material_parameters(materials, scene.instance_materials->read(hit.instance_index), result.surface);
        if (scene.has_medium_interfaces) {
            const auto boundary = scene.instance_media->read(hit.instance_index);
            if_((extract<3>(boundary) & 1u) != 0u, [&] { result.material.eta = bitcast<float>(extract<2>(boundary)); });
        }
        result.supported = supported(scene, materials, hit, result.material);
        result.eta = result.material.eta;
        if_(dot3(result.surface.wo, result.surface.ng) < 0.f, [&] { result.eta = 1.f / result.eta; });
        if_(result.material.kind == static_cast<unsigned>(MaterialKind::Conductor),
            [&] { result.event = static_cast<unsigned>(Event::Reflection); });
    });
    return result;
}

inline Scatter sample_smooth(const Interaction &vertex) {
    auto result = null_scatter();
    if_else(
        vertex.event == static_cast<unsigned>(Event::Reflection),
        [&] { result = sample_smooth_conductor(vertex.material, vertex.surface); },
        [&] {
            result = sample_smooth_dielectric(vertex.material, vertex.surface, Float{1.f}, TransportMode::Radiance);
        });
    return result;
}

inline Bool matches(const Chain &chain, U index, U instance, U event) {
    const auto vertex = chain.vertices.read(index);
    return (extract<0>(vertex) == instance) & (extract<1>(vertex) == event);
}

inline Bool same_chain(const Chain &a, const Chain &b) {
    Bool result = a.valid & b.valid & (a.count == b.count);
    if_(result, [&] {
        for_(0u, a.count, 1u, [&](UInt index) {
            const auto vertex = a.vertices.read(index);
            if_(!matches(b, index, extract<0>(vertex), extract<1>(vertex)), [&] {
                result = false;
                break_();
            });
        });
    });
    return result;
}

// Capture the complete smooth chain without imposing an emitter plane. A
// reflecting seed may first travel away from the eventual light endpoint.
inline void trace_chain(const GpuScene &scene, const GpuMaterials &materials, const Surface &receiver, V3 seed,
                        U max_vertices, Chain &chain) {
    chain.count = 0u;
    chain.valid = false;
    Float3 direction = normalized(seed);
    Float3 origin = offset_ray_origin(receiver.position, receiver.ng, direction, receiver.position_error);
    while_([] { return Bool{true}; },
           [&] {
               const auto hit = trace_scene(scene, Ray{origin, direction, Float{0.f}, Float{ray_max}});
               if_(!hit.hit, [&] {
                   chain.valid = chain.count > 0u;
                   break_();
               });
               const auto vertex = interaction(scene, materials, hit, direction);
               const auto &surface = vertex.surface;
               if_(vertex.null_boundary, [&] {
                   origin = offset_ray_origin(surface.position, surface.ng, direction, surface.position_error);
                   continue_();
               });
               if_(!vertex.supported, [&] {
                   chain.valid = chain.count > 0u;
                   break_();
               });
               if_((chain.count == max_chain_vertices) | (chain.count == max_vertices), [&] { break_(); });

               const auto scattered = sample_smooth(vertex);
               if_(!accepted_event(vertex.event, scattered), [&] { break_(); });
               chain.vertices.write(chain.count, make_uint2(hit.instance_index, vertex.event));
               chain.count += 1u;
               direction = normalized(scattered.wi);
               origin = offset_ray_origin(surface.position, surface.ng, direction, surface.position_error);
           });
}

} // namespace sowilo::gpu::manifold
