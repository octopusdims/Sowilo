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
                                    UInt volume_seed, UInt medium, UInt &invalid,
                                    volume::TransmittanceMethod method = {},
                                    VolumeSamplingKind distance_sampling = VolumeSamplingKind::Functional,
                                    FunctionalSamplingSettings functional = {},
                                    const volume::TransmittanceOptions &options = {}) {
    Float3 emitted = runes::float3{}, beta = runes::float3{1, 1, 1};
    Float start = 0.f, tmin = 0.f;
    while_([&] { return (volume::absolute_max_component(beta) > 0.f) & (invalid == 0u); },
           [&] {
               const auto hit = trace_accepted(scene, materials, Ray{origin, direction, tmin, Float{ray_max}},
                                               cone_width, cone_spread, sampling::pcg_step(cutout_seed));
               Float end = ray_max;
               if_(hit.hit, [&] { end = hit.t; });
               if (distance_sampling == VolumeSamplingKind::Functional) {
                   const auto integral = volume::sample_functional(
                       volumes, origin + scale(direction, start), direction, end - start, beta,
                       sampling::pcg_step(volume_seed), invalid, medium, method, Bool{false}, volume::UnitFluence{},
                       Float3{runes::float3{1, 1, 1}}, functional, options);
                   emitted += integral.emission;
               } else
                   emitted = emitted + volume::emission_integral(volumes, origin + scale(direction, start), direction,
                                                                 end - start, beta, sampling::pcg_step(volume_seed),
                                                                 invalid, medium, options.statistics);
               if_(!hit.hit, [&] { break_(); });
               if (scene.has_medium_interfaces) {
                   const auto boundary = scene.instance_media->read(hit.instance_index);
                   if_((extract<3>(boundary) & 2u) == 0u, [&] { break_(); });
                   medium = medium_on_side(scene, hit, boundary_normal(scene, hit), direction, medium);
                   start = end;
                   tmin = maximum(next_float_up(end), 0x1p-126f);
               } else
                   break_();
           });
    return emitted;
}
} // namespace sowilo::gpu
