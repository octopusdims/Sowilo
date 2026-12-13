#pragma once
#include "core/shader.hpp"
#include "transport/tracking_segment.hpp"

namespace sowilo::dsl::volume {
// Unbiased source integral on a fixed direction, with extinction (including
// scattering) in the transmittance. No phase direction is sampled on this ray.
// beta is retained across null mesh interfaces by the integrator.
inline Float3 emission_integral(const VolumeResources &volumes, Float3 origin, Float3 direction, Float limit,
                                Var<runes::float3> &beta, UInt seed, Var<std::uint32_t> &invalid,
                                UInt medium = UInt{0u}, QueryStatistics *statistics = nullptr,
                                const SpectralContext *spectral = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, true, statistics, QueryRole::Transport, spectral);
    const bool spectral_spatial = spectral && volumes.spectral_spatial();
    Var emitted = runes::float3{};
    Var state = seed;
    Var t = 0.f;
    $while (all(t < limit, invalid == 0u, absolute_max_component(beta) > 0.f)) {
        const auto segment = walker.interval(t, limit);
        check_interval(t, segment.end, invalid);
        check_tracking_rate(segment.candidate_rate, invalid);
        $if (invalid != 0u) {
            $break;
        };
        if (spectral) {
            const auto analytic = [&] {
                spectral_homogeneous_segment(segment.homogeneous_extinction.x, segment.homogeneous_emission.x,
                                             segment.end - t, beta, &emitted);
                t = segment.end;
            };
            if (!spectral_spatial) {
                analytic();
                return;
            }
            $if (!segment.heterogeneous) {
                analytic();
                $continue;
            };
        } else {
            $if (!segment.heterogeneous) {
                emitted += beta * segment.homogeneous_emission *
                           attenuation_integral(segment.homogeneous_extinction, segment.end - t);
                beta *= exponential(segment.homogeneous_extinction, segment.end - t);
                t = segment.end;
                $continue;
            };
        }
        $if (segment.candidate_rate == 0.f) {
            emitted += beta * segment.homogeneous_emission * (segment.end - t);
            t = segment.end;
            $continue;
        };
        $while (all(t < segment.end, invalid == 0u)) {
            const auto candidate = next_candidate(t, segment.candidate_rate, state);
            $if (candidate >= segment.end) {
                t = segment.end;
                $break;
            };
            t = candidate;
            if (spectral_spatial) {
                record_spatial_candidate(statistics);
                const auto c = checked_spatial_event(walker, segment, t, invalid);
                $if (invalid != 0u) {
                    $break;
                };
                const Float rate = segment.candidate_rate, incident = beta.x;
                emitted += ((incident * c.emission.x) / rate);
                const auto transmitted = incident * (1.f - c.extinction.x / rate);
                beta = Float3{transmitted};
                $if (transmitted == 0.f) {
                    $break;
                };
                return;
            }
            const auto c = walker.coefficients(t);
            check_majorant(c, segment.extinction_majorant, invalid);
            $if (invalid != 0u) {
                $break;
            };
            emitted += beta * c.emission * (1.f / segment.candidate_rate);
            beta *= Float{1.f} - c.extinction * (1.f / segment.candidate_rate);
        };
    };
    // Validated extinction and checked majorants keep transmittance in [0,1].
    check_tracking_weight(emitted, invalid);
    return emitted;
}
} // namespace sowilo::dsl::volume
