#pragma once
#include "volume/tracking_common.hpp"
#include "volume/traversal.hpp"

namespace sowilo::gpu::volume {
// Distance is meaningful only for a real scattering event. beta is the weighted
// scattering/escape contribution, not a transmittance estimate or distance PDF.
struct Collision {
    Bool scattered = false;
    Float distance = 0.f;
};
inline Collision sample(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, Float3 &beta, UInt seed,
                        UInt &invalid, UInt medium = UInt{0u}, Float3 *radiance = nullptr,
                        TrackingStatistics *statistics = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, radiance && volumes.emissive, statistics, false);
    Collision result;
    UInt state = seed;
    Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & !result.scattered & (absolute_max_component(beta) > 0.f); },
           [&] {
               const auto segment = walker.interval(t, limit);
               check_interval(t, segment.end, invalid);
               check_tracking_rate(segment.candidate_rate, invalid);
               if_(invalid != 0u, [&] { break_(); });
               if_(!segment.heterogeneous & (maximum_component(segment.homogeneous_scattering) == 0.f), [&] {
                   if (radiance && volumes.emissive)
                       *radiance =
                           *radiance + beta * segment.homogeneous_emission *
                                           attenuation_integral(segment.homogeneous_extinction, segment.end - t);
                   beta = beta * exponential(segment.homogeneous_extinction, segment.end - t);
                   t = segment.end;
                   continue_();
               });
               if_(segment.candidate_rate == 0.f, [&] {
                   if (radiance && volumes.emissive)
                       *radiance = *radiance + scale(beta * segment.homogeneous_emission, segment.end - t);
                   t = segment.end;
                   continue_();
               });
               while_([&] { return (t < segment.end) & !result.scattered & (invalid == 0u); },
                      [&] {
                          const auto candidate = next_candidate(t, segment.candidate_rate, state);
                          if_(candidate >= segment.end, [&] {
                              t = segment.end;
                              break_();
                          });
                          t = candidate;
                          if (statistics) statistics->direct_tracking_events += 1u;
                          const auto c = walker.coefficients(t);
                          check_majorant(c, segment.extinction_majorant, invalid);
                          if_(invalid != 0u, [&] { break_(); });
                          // A Poisson candidate estimates the source integral before choosing
                          // scattering/null continuation, including absorption-only sources.
                          if (radiance && volumes.emissive)
                              *radiance = *radiance + scale(beta * c.emission, 1.f / segment.candidate_rate);
                          const auto null = splat(segment.candidate_rate) - c.extinction;
                          const auto s = absolute_max_component(beta * c.scattering),
                                     n = absolute_max_component(beta * null);
                          if_(s + n <= 0.f, [&] {
                              beta = runes::float3{};
                              break_();
                          });
                          const auto p = s / (s + n);
                          if_else(
                              random(state) < p,
                              [&] {
                                  beta = scale(beta * c.scattering, 1.f / (segment.candidate_rate * p));
                                  result.scattered = true;
                                  result.distance = t;
                              },
                              [&] { beta = scale(beta * null, 1.f / (segment.candidate_rate * (1.f - p))); });
                          check_tracking_weight(beta, invalid);
                      });
           });
    check_tracking_weight(beta, invalid);
    if (radiance && volumes.emissive) check_tracking_weight(*radiance, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
