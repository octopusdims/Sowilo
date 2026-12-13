#pragma once
#include "core/shader.hpp"
#include "transport/tracking_segment.hpp"
#include "transport/statistics.hpp"
#include <memory>

namespace sowilo::dsl::volume {
// Distance is meaningful only for a real scattering event.
struct Collision {
    Var<bool> scattered = false;
    Var<float> distance = 0.f;
};
inline Collision sample(const VolumeResources &volumes, Float3 origin, Float3 direction, Float limit,
                        Var<runes::float3> &beta, UInt seed, Var<std::uint32_t> &invalid, UInt medium = UInt{0u},
                        Var<runes::float3> *radiance = nullptr, QueryStatistics *queries = nullptr,
                        TrackingEventStatistics *events = nullptr, bool stratified_first = false,
                        const SpectralContext *spectral = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, radiance && volumes.emissive(), queries,
                  QueryRole::Transport, spectral);
    const bool spectral_spatial = spectral && volumes.spectral_spatial();
    Collision result;
    Var state = seed;
    Var t = 0.f;
    std::unique_ptr<Var<bool>> first_candidate;
    if (stratified_first) first_candidate = std::make_unique<Var<bool>>(true);
    $while (all(t < limit, invalid == 0u, !result.scattered, absolute_max_component(beta) > 0.f)) {
        const auto segment = walker.interval(t, limit);
        check_interval(t, segment.end, invalid);
        check_tracking_rate(segment.candidate_rate, invalid);
        $if (invalid != 0u) {
            $break;
        };
        if (spectral) {
            const auto no_scattering = segment.homogeneous_scattering.x == 0.f;
            $if (spectral_spatial ? all(!segment.heterogeneous, no_scattering) : no_scattering) {
                spectral_homogeneous_segment(segment.homogeneous_extinction.x, segment.homogeneous_emission.x,
                                             segment.end - t, beta, volumes.emissive() ? radiance : nullptr);
                t = segment.end;
                $continue;
            };
        } else {
            $if (all(!segment.heterogeneous, maximum_component(segment.homogeneous_scattering) == 0.f)) {
                if (radiance && volumes.emissive())
                    *radiance += beta * segment.homogeneous_emission *
                                 attenuation_integral(segment.homogeneous_extinction, segment.end - t);
                beta *= exponential(segment.homogeneous_extinction, segment.end - t);
                t = segment.end;
                $continue;
            };
        }
        $if (segment.candidate_rate == 0.f) {
            if (radiance && volumes.emissive()) *radiance += beta * segment.homogeneous_emission * (segment.end - t);
            t = segment.end;
            $continue;
        };
        $while (all(t < segment.end, !result.scattered, invalid == 0u)) {
            const auto candidate = [&] {
                if (!first_candidate) return next_candidate(t, segment.candidate_rate, state);
                Var draw = random(state);
                $if (*first_candidate) {
                    // A Sobol path dimension is already stratified. Preserve
                    // its first distance draw instead of permuting it with
                    // PCG; later candidates retain the local retry stream.
                    draw = sowilo::dsl::unit_float(seed);
                    *first_candidate = false;
                };
                return candidate_from_uniform(t, segment.candidate_rate, draw);
            }();
            $if (candidate >= segment.end) {
                t = segment.end;
                $break;
            };
            t = candidate;
            if (events) events->direct_tracking_events += 1u;
            if (spectral) {
                const auto rate = def(segment.candidate_rate);
                const auto continue_spectral = [&](Float extinction, Float scattering, const auto &emission) {
                    $if (invalid != 0u) {
                        $break;
                    };
                    const auto incident = beta.x;
                    if (radiance && volumes.emissive()) *radiance += ((incident * emission()) / rate);
                    const auto continuation = scattering + (rate - extinction);
                    $if (continuation <= 0.f) {
                        beta = runes::float3{};
                        $break;
                    };
                    // After probability division, scatter and null have the same weight.
                    const auto probability = scattering / continuation;
                    $if (random(state) < probability) {
                        result.scattered = true;
                        result.distance = t;
                    };
                    const auto continued = incident * (continuation / rate);
                    beta = Float3{continued};
                    check_tracking_weight(beta, invalid);
                    $if (continued == 0.f) {
                        $break;
                    };
                };
                if (spectral_spatial) {
                    record_spatial_candidate(queries);
                    const auto c = checked_spatial_event(walker, segment, t, invalid);
                    continue_spectral(c.extinction.x, c.scattering.x, [&] { return c.emission.x; });
                } else {
                    const auto extinction = def(segment.homogeneous_extinction);
                    check_extinction(extinction, Float3{runes::float3{}}, Float3{rate}, invalid);
                    continue_spectral(extinction.x, segment.homogeneous_scattering.x,
                                      [&] { return segment.homogeneous_emission.x; });
                }
                return;
            }
            const auto c = walker.coefficients(t);
            check_majorant(c, segment.extinction_majorant, invalid);
            $if (invalid != 0u) {
                $break;
            };
            // A Poisson candidate estimates the source integral before choosing
            // scattering/null continuation, including absorption-only sources.
            if (radiance && volumes.emissive()) *radiance += beta * c.emission * (1.f / segment.candidate_rate);
            const auto null = segment.candidate_rate - c.extinction;
            const auto s = absolute_max_component(beta * c.scattering), n = absolute_max_component(beta * null);
            $if (s + n <= 0.f) {
                beta = runes::float3{};
                $break;
            };
            const auto p = s / (s + n);
            $if (random(state) < p) {
                beta = beta * c.scattering * (1.f / (segment.candidate_rate * p));
                result.scattered = true;
                result.distance = t;
            } $else {
                beta = beta * null * (1.f / (segment.candidate_rate * (1.f - p)));
            };
            check_tracking_weight(beta, invalid);
        };
    };
    check_tracking_weight(beta, invalid);
    if (radiance && volumes.emissive()) check_tracking_weight(*radiance, invalid);
    return result;
}
} // namespace sowilo::dsl::volume
