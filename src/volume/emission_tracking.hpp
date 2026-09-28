#pragma once
#include "volume/tracking_common.hpp"
#include "volume/traversal.hpp"

namespace sowilo::gpu::volume {
// Unbiased source integral on a fixed direction, with extinction (including
// scattering) in the transmittance. No phase direction is sampled on this ray.
// beta is retained across null mesh interfaces by the integrator.
inline Float3 emission_integral(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, Float3 &beta, UInt seed,
                                UInt &invalid, UInt medium = UInt{0u}, TrackingStatistics *statistics = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, true, statistics, false);
    Float3 emitted = runes::float3{};
    UInt state = seed;
    Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & (absolute_max_component(beta) > 0.f); },
           [&] {
               const auto segment = walker.interval(t, limit);
               check_interval(t, segment.end, invalid);
               check_tracking_rate(segment.candidate_rate, invalid);
               if_(invalid != 0u, [&] { break_(); });
               if_(!segment.heterogeneous, [&] {
                   emitted = emitted + beta * segment.homogeneous_emission *
                                           attenuation_integral(segment.homogeneous_extinction, segment.end - t);
                   beta = beta * exponential(segment.homogeneous_extinction, segment.end - t);
                   t = segment.end;
                   continue_();
               });
               if_(segment.candidate_rate == 0.f, [&] {
                   emitted = emitted + scale(beta * segment.homogeneous_emission, segment.end - t);
                   t = segment.end;
                   continue_();
               });
               while_([&] { return (t < segment.end) & (invalid == 0u); },
                      [&] {
                          const auto candidate = next_candidate(t, segment.candidate_rate, state);
                          if_(candidate >= segment.end, [&] {
                              t = segment.end;
                              break_();
                          });
                          t = candidate;
                          const auto c = walker.coefficients(t);
                          check_majorant(c, segment.extinction_majorant, invalid);
                          if_(invalid != 0u, [&] { break_(); });
                          emitted = emitted + scale(beta * c.emission, 1.f / segment.candidate_rate);
                          beta = beta * (splat(Float{1.f}) - scale(c.extinction, 1.f / segment.candidate_rate));
                      });
           });
    // Validated extinction and checked majorants keep transmittance in [0,1].
    check_tracking_weight(emitted, invalid);
    return emitted;
}
} // namespace sowilo::gpu::volume
