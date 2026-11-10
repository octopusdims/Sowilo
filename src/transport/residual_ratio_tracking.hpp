#pragma once
#include "transport/tracking_segment.hpp"

namespace sowilo::dsl::volume {
inline Float3 residual_ratio_transmittance(const VolumeResources &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                           Var<std::uint32_t> &invalid, UInt medium = UInt{0u},
                                           const TransmittanceOptions &options = {}, float rate_scale = 1.f,
                                           const SpectralContext *spectral = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, options.statistics, QueryRole::Extinction,
                  spectral);
    Var<runes::float3> tr = runes::float3{1, 1, 1};
    Var<std::uint32_t> state = seed;
    Var<float> t = 0.f;
    while_([&] { return (t.load() < limit) & (invalid.load() == 0u) & (maximum_component(tr.load()) > 0.f); },
           [&] {
               const auto segment = walker.interval(t.load(), limit);
               check_interval(t.load(), segment.end.load(), invalid);
               if_(invalid.load() != 0u, [&] { break_(); });
               const auto bound = segment.heterogeneous_extinction_bound.load();
               if_(maximum_component(bound) == 0.f, [&] {
                   tr.store(tr.load() *
                            exponential(segment.homogeneous_extinction.load(), segment.end.load() - t.load()));
                   t.store(segment.end.load());
                   continue_();
               });
               // Controls depend on cell geometry, not the current ray length. Min/mean
               // variants are available for isolated comparisons using the same tracker.
               const auto parameters =
                   tracking_segment(segment, TransmittanceKind::ResidualRatio, options.control, invalid, rate_scale,
                                    spectral != nullptr);
               const auto &control = parameters.control;
               // Extinction is in [lower,bound], so this rate bounds the absolute residual
               // in every RGB channel. Homogeneous extinction never inflates the rate.
               const auto rate = parameters.candidate_rate.load();
               while_(
                   [&] {
                       return (t.load() < segment.end.load()) & (invalid.load() == 0u) &
                              (maximum_component(tr.load()) > 0.f);
                   },
                   [&] {
                       Var<float> candidate = segment.end.load();
                       if_(rate > 0.f, [&] { candidate.store(next_candidate(t.load(), rate, state)); });
                       // Interleave analytic attenuation and residual weights; multiplying
                       // exp(-control * full_length) first can underflow before compensation.
                       const auto end = minimum(candidate.load(), segment.end.load());
                       tr.store(tr.load() *
                                exponential(segment.homogeneous_extinction.load() + control.load(), end - t.load()));
                       if_(candidate.load() >= segment.end.load(), [&] {
                           t.store(segment.end.load());
                           break_();
                       });
                       t.store(candidate.load());
                       if (spectral) record_spatial_candidate(options.statistics);
                       const auto residual = checked_residual(walker, segment, control, t.load(), invalid);
                       if_(invalid.load() != 0u, [&] { break_(); });
                       tr.store(tr.load() *
                                transmittance_event_weight(residual, rate, state, TransmittanceKind::ResidualRatio));
                       // Negative residuals produce factors above one. Never clamp them.
                       check_tracking_weight(tr.load(), invalid);
                       if (options.roulette) transmittance_roulette(tr, state);
                   });
           });
    check_tracking_weight(tr.load(), invalid);
    return tr.load();
}
} // namespace sowilo::dsl::volume
