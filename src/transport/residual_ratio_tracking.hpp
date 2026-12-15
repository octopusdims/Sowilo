#pragma once
#include "core/shader.hpp"
#include "transport/tracking_segment.hpp"

namespace sowilo::dsl::volume {
inline Float3 residual_ratio_transmittance(const VolumeResources &volumes, Float3 origin, Float3 direction, Float limit,
                                           UInt seed, Var<std::uint32_t> &invalid, UInt medium = 0u,
                                           const TransmittanceOptions &options = {}, float rate_scale = 1.f,
                                           const SpectralContext *spectral = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, options.statistics, QueryRole::Extinction,
                  spectral);
    Var tr = runes::float3{1, 1, 1};
    Var state = seed;
    Var t = 0.f;
    $while (all(t < limit, invalid == 0u, maximum_component(tr) > 0.f)) {
        const auto segment = walker.interval(t, limit);
        check_interval(t, segment.end, invalid);
        $if (invalid != 0u) {
            $break;
        };
        const Float3 bound = segment.heterogeneous_extinction_bound;
        $if (!tracking_range(bound, Float3{0.f})) {
            tr *= exponential(segment.homogeneous_extinction, segment.end - t);
            t = segment.end;
            $continue;
        };
        // Controls depend on cell geometry, not the current ray length. Min/mean
        // variants are available for isolated comparisons using the same tracker.
        const auto parameters = tracking_segment(segment, TransmittanceKind::ResidualRatio, options.control, invalid,
                                                 rate_scale, spectral != nullptr);
        const auto &control = parameters.control;
        // Extinction is in [lower,bound], so this rate bounds the absolute residual
        // in every RGB channel. Homogeneous extinction never inflates the rate.
        const Float rate = parameters.candidate_rate;
        $while (all(t < segment.end, invalid == 0u, maximum_component(tr) > 0.f)) {
            Var candidate = clone(segment.end);
            $if (rate > 0.f) {
                candidate = next_candidate(t, rate, state);
            };
            // Interleave analytic attenuation and residual weights; multiplying
            // exp(-control * full_length) first can underflow before compensation.
            const auto end = min(candidate, segment.end);
            tr *= exponential(segment.homogeneous_extinction + control, end - t);
            $if (candidate >= segment.end) {
                t = segment.end;
                $break;
            };
            t = candidate;
            if (spectral) record_spatial_candidate(options.statistics);
            const auto residual = checked_residual(walker, segment, control, t, invalid);
            $if (invalid != 0u) {
                $break;
            };
            tr *= transmittance_event_weight(residual, rate, state, TransmittanceKind::ResidualRatio);
            // Negative residuals produce factors above one. Never clamp them.
            check_tracking_weight(tr, invalid);
            if (options.roulette) transmittance_roulette(tr, state);
        };
        // The analytic tail can cross the roulette threshold without an event.
        // Only gamble if another interval remains to be traced.
        if (options.roulette) {
            $if (all(t < limit, invalid == 0u)) {
                transmittance_roulette(tr, state);
            };
        }
    };
    check_tracking_weight(tr, invalid);
    return tr;
}
} // namespace sowilo::dsl::volume
