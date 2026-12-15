#pragma once
#include "core/shader.hpp"
#include "transport/tracking_segment.hpp"
#include "transport/settings.hpp"

namespace sowilo::dsl::volume::detail {
inline Float3 tracking_transmittance(const VolumeResources &volumes, Float3 origin, Float3 direction, Float limit,
                                     UInt seed, Var<std::uint32_t> &invalid, UInt medium, TransmittanceKind estimator,
                                     const TransmittanceOptions &options, const SpectralContext *spectral = nullptr) {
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
        const auto parameters = tracking_segment(segment, estimator, options.control, invalid);
        tr *= exponential(segment.homogeneous_extinction + parameters.control, segment.end - t);
        const Float rate = parameters.candidate_rate;
        $if (invalid != 0u) {
            $break;
        };
        $if (rate == 0.f) {
            t = segment.end;
            $continue;
        };
        $while (all(t < segment.end, invalid == 0u, maximum_component(tr) > 0.f)) {
            const auto candidate = next_candidate(t, rate, state);
            $if (candidate >= segment.end) {
                t = segment.end;
                $break;
            };
            t = candidate;
            if (spectral) record_spatial_candidate(options.statistics);
            const auto residual = checked_residual(walker, segment, parameters.control, t, invalid);
            $if (invalid != 0u) {
                $break;
            };
            tr *= transmittance_event_weight(residual, rate, state, estimator);
            check_tracking_weight(tr, invalid);
            if (estimator == TransmittanceKind::Ratio && options.roulette) transmittance_roulette(tr, state);
        };
        if (estimator == TransmittanceKind::Ratio && options.roulette) {
            $if (all(t < limit, invalid == 0u)) {
                transmittance_roulette(tr, state);
            };
        }
    };
    check_tracking_weight(tr, invalid);
    return tr;
}
} // namespace sowilo::dsl::volume::detail
