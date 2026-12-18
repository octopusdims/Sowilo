#pragma once
#include "core/shader.hpp"
#include "integrator/medium_boundary.hpp"
#include "integrator/light_sampling.hpp"
#include "scene/resources.hpp"

namespace sowilo::dsl {
// The hit carries the unoffset length of the last segment. The shortened
// shadow ray is for occlusion only and would give a different mip level.
inline void apply_emitter_coverage(const GeometryResources &scene, const SceneResources &resources, const Hit &endpoint,
                                   Float3 origin, Float3 wi, Float width, Float spread, const runes::Float *shutter,
                                   Var<runes::float3> &value, Var<bool> *support = nullptr) {
    if (!resources.lights.area.count || !has_feature(resources.materials.features, MaterialFeature::Cutouts)) return;
    $if(endpoint.hit) {
        const Ray incoming{origin, wi, 0.f, endpoint.t};
        const auto coverage = cutout_coverage(scene, resources.materials, endpoint, width, spread, incoming, shutter);
        value *= coverage;
        if (support) *support = all(*support, coverage > 0.f);
    };
}

inline void apply_emitter_coverage(const GeometryResources &scene, const SceneResources &resources,
                                   DirectLightSample &light, Float3 origin, Float width, Float spread,
                                   const runes::Float *shutter) {
    apply_emitter_coverage(scene, resources, light.endpoint, origin, light.wi, width, spread, shutter, light.radiance,
                           light.source_support ? &*light.source_support : nullptr);
}

// Receiver support, diagnostics, phase/BSDF evaluation and arithmetic order are
// caller-owned. Only the shared visibility/transmittance connection lives here.
template <class Add>
void connect_direct_radiance(const GeometryResources &scene, const MaterialResources &materials,
                             const VolumeResources &volumes, const Ray &shadow, Float cone_width, Float cone_spread,
                             UInt cutout_seed, UInt volume_seed, UInt medium, Var<std::uint32_t> &invalid,
                             volume::TransmittanceMethod method, const volume::TransmittanceOptions &options,
                             const runes::Float *shutter, const SpectralContext *spectral, Add &&add) {
    const auto tr = connection_transmittance(scene, materials, volumes, shadow, cone_width, cone_spread, cutout_seed,
                                             volume_seed, medium, invalid, method, options, shutter, spectral);
    $if (absolute_max(tr) > 0.f) {
        add(tr);
    };
}
} // namespace sowilo::dsl
