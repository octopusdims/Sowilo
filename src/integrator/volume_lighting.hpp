#pragma once
#include "integrator/medium_boundary.hpp"
#include "volume/emitter_sampling.hpp"
#include "volume/emission_tracking.hpp"
#include "volume/functional_sampling.hpp"

namespace sowilo::gpu {
// Integrate all directly reachable emission along the sampled direction.
// The sampled point only proposes a direction; it is not a shadow endpoint.
inline Float3 volume_light_radiance(const GpuScene &scene, const GpuMaterials &materials, const GpuVolumes &volumes,
                                    V3 origin, V3 direction, F cone_width, F cone_spread, UInt cutout_seed,
                                    Var<std::uint32_t> volume_seed, UInt medium, Var<std::uint32_t> &invalid,
                                    volume::TransmittanceMethod method = {},
                                    VolumeSamplingKind distance_sampling = VolumeSamplingKind::Functional,
                                    FunctionalSamplingSettings functional = {},
                                    const volume::TransmittanceOptions &options = {}) {
    Var<runes::float3> emitted = runes::float3{}, beta = runes::float3{1, 1, 1};
    visit_straight_medium_segments(
        scene, materials, origin, direction, Float{ray_max}, Float{0.f}, cone_width, cone_spread, cutout_seed, medium,
        invalid, [&](F) { return volume::absolute_max_component(beta.load()) > 0.f; },
        [&](F start, F end, UInt current_medium) {
            if (distance_sampling == VolumeSamplingKind::Functional) {
                const auto integral = volume::sample_functional_segment(
                    volumes, origin + scale(direction, start), direction, end - start, beta.load(),
                    sampling::pcg_step(volume_seed), invalid, current_medium, method, Bool{false},
                    volume::UnitFluence{}, Float3{runes::float3{1, 1, 1}}, functional, options);
                emitted.store(emitted.load() + (integral.segment.source_radiance.load()));
                beta.store(integral.segment.continuation.throughput.load());
            } else
                emitted.store(emitted.load() + volume::emission_integral(volumes, origin + scale(direction, start),
                                                                         direction, end - start, beta,
                                                                         sampling::pcg_step(volume_seed), invalid,
                                                                         current_medium, options.statistics));
        },
        [] {});
    return emitted.load();
}
} // namespace sowilo::gpu
