#pragma once
#include "transport/tracking_segment.hpp"

namespace sowilo::dsl::volume {
// Unbiased source integral on a fixed direction, with extinction (including
// scattering) in the transmittance. No phase direction is sampled on this ray.
// beta is retained across null mesh interfaces by the integrator.
inline Float3 emission_integral(const VolumeResources &volumes, V3 origin, V3 direction, F limit,
                                Var<runes::float3> &beta, UInt seed, Var<std::uint32_t> &invalid,
                                UInt medium = UInt{0u}, QueryStatistics *statistics = nullptr,
                                const SpectralContext *spectral = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, true, statistics, QueryRole::Transport, spectral);
    const bool spectral_spatial = spectral && volumes.spectral_spatial();
    Var<runes::float3> emitted = runes::float3{};
    Var<std::uint32_t> state = seed;
    Var<float> t = 0.f;
    while_([&] { return (t.load() < limit) & (invalid.load() == 0u) & (absolute_max_component(beta.load()) > 0.f); },
           [&] {
               const auto segment = walker.interval(t.load(), limit);
               check_interval(t.load(), segment.end.load(), invalid);
               check_tracking_rate(segment.candidate_rate.load(), invalid);
               if_(invalid.load() != 0u, [&] { break_(); });
               if (spectral) {
                   const auto analytic = [&] {
                       spectral_homogeneous_segment(extract<0>(segment.homogeneous_extinction.load()),
                                                    extract<0>(segment.homogeneous_emission.load()),
                                                    segment.end.load() - t.load(), beta, &emitted);
                       t.store(segment.end.load());
                   };
                   if (!spectral_spatial) {
                       analytic();
                       return;
                   }
                   if_(!segment.heterogeneous.load(), [&] {
                       analytic();
                       continue_();
                   });
               } else {
                   if_(!segment.heterogeneous.load(), [&] {
                       emitted.store(emitted.load() + beta.load() * segment.homogeneous_emission.load() *
                                                          attenuation_integral(segment.homogeneous_extinction.load(),
                                                                               segment.end.load() - t.load()));
                       beta.store(beta.load() *
                                  exponential(segment.homogeneous_extinction.load(), segment.end.load() - t.load()));
                       t.store(segment.end.load());
                       continue_();
                   });
               }
               if_(segment.candidate_rate.load() == 0.f, [&] {
                   emitted.store(emitted.load() + scale(beta.load() * segment.homogeneous_emission.load(),
                                                        segment.end.load() - t.load()));
                   t.store(segment.end.load());
                   continue_();
               });
               while_([&] { return (t.load() < segment.end.load()) & (invalid.load() == 0u); },
                      [&] {
                          const auto candidate = next_candidate(t.load(), segment.candidate_rate.load(), state);
                          if_(candidate >= segment.end.load(), [&] {
                              t.store(segment.end.load());
                              break_();
                          });
                          t.store(candidate);
                          if (spectral_spatial) {
                              record_spatial_candidate(statistics);
                              const auto c = checked_spatial_event(walker, segment, t.load(), invalid);
                              if_(invalid.load() != 0u, [&] { break_(); });
                              const auto rate = segment.candidate_rate.load(), incident = extract<0>(beta.load());
                              emitted.store(emitted.load() + splat((incident * extract<0>(c.emission.load())) / rate));
                              const auto transmitted = incident * (1.f - extract<0>(c.extinction.load()) / rate);
                              beta.store(splat(transmitted));
                              if_(transmitted == 0.f, [&] { break_(); });
                              return;
                          }
                          const auto c = walker.coefficients(t.load());
                          check_majorant(c, segment.extinction_majorant.load(), invalid);
                          if_(invalid.load() != 0u, [&] { break_(); });
                          emitted.store(emitted.load() +
                                        scale(beta.load() * c.emission.load(), 1.f / segment.candidate_rate.load()));
                          beta.store(beta.load() * (splat(Float{1.f}) -
                                                    scale(c.extinction.load(), 1.f / segment.candidate_rate.load())));
                      });
           });
    // Validated extinction and checked majorants keep transmittance in [0,1].
    check_tracking_weight(emitted.load(), invalid);
    return emitted.load();
}
} // namespace sowilo::dsl::volume
