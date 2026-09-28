#pragma once
#include "volume/tracking_segment.hpp"

namespace sowilo::gpu::volume {
inline Float3 residual_ratio_transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                           UInt &invalid, UInt medium = UInt{0u},
                                           const TransmittanceOptions &options = {}, float rate_scale = 1.f) {
    Walker walker(volumes, origin, direction, limit, medium, false, options.statistics);
    Float3 tr = runes::float3{1, 1, 1};
    UInt state = seed;
    Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & (maximum_component(tr) > 0.f); },
           [&] {
               const auto segment = walker.interval(t, limit);
               check_interval(t, segment.end, invalid);
               if_(invalid != 0u, [&] { break_(); });
               const auto bound = segment.heterogeneous_extinction_bound;
               if_(maximum_component(bound) == 0.f, [&] {
                   tr = tr * exponential(segment.homogeneous_extinction, segment.end - t);
                   t = segment.end;
                   continue_();
               });
               // Controls depend on cell geometry, not the current ray length. Min/mean
               // variants are available for isolated comparisons using the same tracker.
               const auto parameters =
                   tracking_segment(segment, TransmittanceKind::ResidualRatio, options.control, invalid, rate_scale);
               const auto &control = parameters.control;
               // Extinction is in [lower,bound], so this rate bounds the absolute residual
               // in every RGB channel. Homogeneous extinction never inflates the rate.
               const auto rate = parameters.candidate_rate;
               while_([&] { return (t < segment.end) & (invalid == 0u) & (maximum_component(tr) > 0.f); },
                      [&] {
                          Float candidate = segment.end;
                          if_(rate > 0.f, [&] { candidate = next_candidate(t, rate, state); });
                          // Interleave analytic attenuation and residual weights; multiplying
                          // exp(-control * full_length) first can underflow before compensation.
                          const auto end = minimum(candidate, segment.end);
                          tr = tr * exponential(segment.homogeneous_extinction + control.average(t, end), end - t);
                          if_(candidate >= segment.end, [&] {
                              t = segment.end;
                              break_();
                          });
                          t = candidate;
                          const auto residual = checked_residual(walker, segment, control, t, invalid);
                          if_(invalid != 0u, [&] { break_(); });
                          tr = tr * transmittance_event_weight(residual, rate, state, TransmittanceKind::ResidualRatio);
                          // Negative residuals produce factors above one. Never clamp them.
                          check_tracking_weight(tr, invalid);
                          if (options.roulette) transmittance_roulette(tr, state);
                      });
           });
    check_tracking_weight(tr, invalid);
    return tr;
}
} // namespace sowilo::gpu::volume
