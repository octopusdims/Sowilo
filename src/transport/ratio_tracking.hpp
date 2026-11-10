#pragma once
#include "transport/tracking_segment.hpp"
#include "transport/settings.hpp"

namespace sowilo::dsl::volume::detail {
inline Float3 tracking_transmittance(const VolumeResources &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                     Var<std::uint32_t> &invalid, UInt medium, TransmittanceKind estimator,
                                     const TransmittanceOptions &options, const SpectralContext *spectral = nullptr) {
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
               const auto parameters = tracking_segment(segment, estimator, options.control, invalid);
               tr.store(tr.load() * exponential(segment.homogeneous_extinction.load() + parameters.control.load(),
                                                segment.end.load() - t.load()));
               const auto rate = parameters.candidate_rate.load();
               if_(invalid.load() != 0u, [&] { break_(); });
               if_(rate == 0.f, [&] {
                   t.store(segment.end.load());
                   continue_();
               });
               while_(
                   [&] {
                       return (t.load() < segment.end.load()) & (invalid.load() == 0u) &
                              (maximum_component(tr.load()) > 0.f);
                   },
                   [&] {
                       const auto candidate = next_candidate(t.load(), rate, state);
                       if_(candidate >= segment.end.load(), [&] {
                           t.store(segment.end.load());
                           break_();
                       });
                       t.store(candidate);
                       if (spectral) record_spatial_candidate(options.statistics);
                       const auto residual = checked_residual(walker, segment, parameters.control, t.load(), invalid);
                       if_(invalid.load() != 0u, [&] { break_(); });
                       tr.store(tr.load() * transmittance_event_weight(residual, rate, state, estimator));
                       check_tracking_weight(tr.load(), invalid);
                       if (estimator == TransmittanceKind::Ratio && options.roulette) transmittance_roulette(tr, state);
                   });
           });
    check_tracking_weight(tr.load(), invalid);
    return tr.load();
}
} // namespace sowilo::dsl::volume::detail
