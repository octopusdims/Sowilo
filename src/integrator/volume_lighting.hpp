#pragma once
#include "integrator/medium_boundary.hpp"
#include "light/emitter_sampling.hpp"
#include "transport/emission_tracking.hpp"

namespace sowilo::dsl {
// Integrate all directly reachable emission along the sampled direction.
// The sampled point only proposes a direction; it is not a shadow endpoint.
inline Float3 volume_light_radiance(const GeometryResources &scene, const MaterialResources &materials,
                                    const VolumeResources &volumes, V3 origin, V3 direction, F cone_width,
                                    F cone_spread, UInt cutout_seed, Var<std::uint32_t> volume_seed, UInt medium,
                                    Var<std::uint32_t> &invalid, volume::QueryStatistics *statistics = nullptr,
                                    const runes::Float *shutter = nullptr,
                                    const SpectralContext *spectral = nullptr) {
    Var<runes::float3> emitted = runes::float3{}, beta = runes::float3{1, 1, 1};
    visit_straight_medium_segments(
        scene, materials, origin, direction, Float{ray_max}, Float{0.f}, cone_width, cone_spread, cutout_seed, medium,
        invalid, shutter, [&](F) { return volume::absolute_max_component(beta.load()) > 0.f; },
        [&](F start, F end, UInt current_medium) {
            emitted.store(emitted.load() + volume::emission_integral(volumes, origin + scale(direction, start),
                                                                     direction, end - start, beta,
                                                                     sampling::pcg_step(volume_seed), invalid,
                                                                     current_medium, statistics, spectral));
        },
        [] {});
    return emitted.load();
}
} // namespace sowilo::dsl
