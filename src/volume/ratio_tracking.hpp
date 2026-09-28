#pragma once
#include "volume/tracking_segment.hpp"
#include "core/render_settings.hpp"

namespace sowilo::gpu::volume::detail {
inline Float3 tracking_transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                     UInt &invalid, UInt medium, TransmittanceKind estimator,
                                     const TransmittanceOptions &options) {
    Walker walker(volumes, origin, direction, limit, medium, false, options.statistics, false);
    Float3 tr = runes::float3{1, 1, 1};
    UInt state = seed;
    Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & (maximum_component(tr) > 0.f); },
           [&] {
               const auto segment = walker.interval(t, limit);
               check_interval(t, segment.end, invalid);
               if_(invalid != 0u, [&] { break_(); });
               const auto parameters = tracking_segment(segment, estimator, options.control, invalid);
               tr = tr * exponential(segment.homogeneous_extinction + parameters.control.c[0], segment.end - t);
               const auto rate = parameters.candidate_rate;
               if_(invalid != 0u, [&] { break_(); });
               if_(rate == 0.f, [&] {
                   t = segment.end;
                   continue_();
               });
               while_([&] { return (t < segment.end) & (invalid == 0u) & (maximum_component(tr) > 0.f); },
                      [&] {
                          const auto candidate = next_candidate(t, rate, state);
                          if_(candidate >= segment.end, [&] {
                              t = segment.end;
                              break_();
                          });
                          t = candidate;
                          const auto residual = checked_residual(walker, segment, parameters.control, t, invalid);
                          if_(invalid != 0u, [&] { break_(); });
                          tr = tr * transmittance_event_weight(residual, rate, state, estimator);
                          check_tracking_weight(tr, invalid);
                          if (estimator == TransmittanceKind::Ratio && options.roulette)
                              transmittance_roulette(tr, state);
                      });
           });
    check_tracking_weight(tr, invalid);
    return tr;
}
} // namespace sowilo::gpu::volume::detail
