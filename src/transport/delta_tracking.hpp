#pragma once
#include "transport/tracking_segment.hpp"
#include "transport/statistics.hpp"
#include <memory>

namespace sowilo::dsl::volume {
// Distance is meaningful only for a real scattering event.
struct Collision {
    Var<bool> scattered = false;
    Var<float> distance = 0.f;
};
inline Collision sample(const VolumeResources &volumes, V3 origin, V3 direction, F limit, Var<runes::float3> &beta,
                        UInt seed, Var<std::uint32_t> &invalid, UInt medium = UInt{0u},
                        Var<runes::float3> *radiance = nullptr, QueryStatistics *queries = nullptr,
                        TrackingEventStatistics *events = nullptr, bool stratified_first = false,
                        const SpectralContext *spectral = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, radiance && volumes.emissive(), queries,
                  QueryRole::Transport, spectral);
    const bool spectral_spatial = spectral && volumes.spectral_spatial();
    Collision result;
    Var<std::uint32_t> state = seed;
    Var<float> t = 0.f;
    std::unique_ptr<Var<bool>> first_candidate;
    if (stratified_first) first_candidate = std::make_unique<Var<bool>>(true);
    while_(
        [&] {
            return (t.load() < limit) & (invalid.load() == 0u) & !result.scattered.load() &
                   (absolute_max_component(beta.load()) > 0.f);
        },
        [&] {
            const auto segment = walker.interval(t.load(), limit);
            check_interval(t.load(), segment.end.load(), invalid);
            check_tracking_rate(segment.candidate_rate.load(), invalid);
            if_(invalid.load() != 0u, [&] { break_(); });
            if (spectral) {
                const auto no_scattering = extract<0>(segment.homogeneous_scattering.load()) == 0.f;
                if_(spectral_spatial ? !segment.heterogeneous.load() & no_scattering : no_scattering, [&] {
                    spectral_homogeneous_segment(extract<0>(segment.homogeneous_extinction.load()),
                                                 extract<0>(segment.homogeneous_emission.load()),
                                                 segment.end.load() - t.load(), beta,
                                                 volumes.emissive() ? radiance : nullptr);
                    t.store(segment.end.load());
                    continue_();
                });
            } else {
                if_(!segment.heterogeneous.load() & (maximum_component(segment.homogeneous_scattering.load()) == 0.f),
                    [&] {
                        if (radiance && volumes.emissive())
                            radiance->store(radiance->load() +
                                            beta.load() * segment.homogeneous_emission.load() *
                                                attenuation_integral(segment.homogeneous_extinction.load(),
                                                                     segment.end.load() - t.load()));
                        beta.store(beta.load() *
                                   exponential(segment.homogeneous_extinction.load(), segment.end.load() - t.load()));
                        t.store(segment.end.load());
                        continue_();
                    });
            }
            if_(segment.candidate_rate.load() == 0.f, [&] {
                if (radiance && volumes.emissive())
                    radiance->store(radiance->load() + scale(beta.load() * segment.homogeneous_emission.load(),
                                                             segment.end.load() - t.load()));
                t.store(segment.end.load());
                continue_();
            });
            while_([&] { return (t.load() < segment.end.load()) & !result.scattered.load() & (invalid.load() == 0u); },
                   [&] {
                       const auto candidate = [&] {
                           if (!first_candidate) return next_candidate(t.load(), segment.candidate_rate.load(), state);
                           Var<float> draw = random(state);
                           if_(first_candidate->load(), [&] {
                               // A Sobol path dimension is already stratified. Preserve
                               // its first distance draw instead of permuting it with
                               // PCG; later candidates retain the local retry stream.
                               draw.store(sowilo::dsl::unit_float(seed));
                               first_candidate->store(false);
                           });
                           return candidate_from_uniform(t.load(), segment.candidate_rate.load(), draw.load());
                       }();
                       if_(candidate >= segment.end.load(), [&] {
                           t.store(segment.end.load());
                           break_();
                       });
                       t.store(candidate);
                       if (events) events->direct_tracking_events.store(events->direct_tracking_events.load() + (1u));
                       if (spectral) {
                           const auto rate = segment.candidate_rate.load();
                           const auto continue_spectral = [&](F extinction, F scattering, const auto &emission) {
                               if_(invalid.load() != 0u, [&] { break_(); });
                               const auto incident = extract<0>(beta.load());
                               if (radiance && volumes.emissive())
                                   radiance->store(radiance->load() + splat((incident * emission()) / rate));
                               const auto continuation = scattering + (rate - extinction);
                               if_(continuation <= 0.f, [&] {
                                   beta.store(runes::float3{});
                                   break_();
                               });
                               // After probability division, scatter and null have the same weight.
                               const auto probability = scattering / continuation;
                               if_(random(state) < probability, [&] {
                                   result.scattered.store(true);
                                   result.distance.store(t.load());
                               });
                               const auto continued = incident * (continuation / rate);
                               beta.store(splat(continued));
                               check_tracking_weight(beta.load(), invalid);
                               if_(continued == 0.f, [&] { break_(); });
                           };
                           if (spectral_spatial) {
                               record_spatial_candidate(queries);
                               const auto c = checked_spatial_event(walker, segment, t.load(), invalid);
                               continue_spectral(extract<0>(c.extinction.load()), extract<0>(c.scattering.load()),
                                                 [&] { return extract<0>(c.emission.load()); });
                           } else {
                               const auto extinction = segment.homogeneous_extinction.load();
                               check_extinction(extinction, Float3{runes::float3{}}, splat(rate), invalid);
                               continue_spectral(extract<0>(extinction),
                                                 extract<0>(segment.homogeneous_scattering.load()),
                                                 [&] { return extract<0>(segment.homogeneous_emission.load()); });
                           }
                           return;
                       }
                       const auto c = walker.coefficients(t.load());
                       check_majorant(c, segment.extinction_majorant.load(), invalid);
                       if_(invalid.load() != 0u, [&] { break_(); });
                       // A Poisson candidate estimates the source integral before choosing
                       // scattering/null continuation, including absorption-only sources.
                       if (radiance && volumes.emissive())
                           radiance->store(radiance->load() +
                                           scale(beta.load() * c.emission.load(), 1.f / segment.candidate_rate.load()));
                       const auto null = splat(segment.candidate_rate.load()) - c.extinction.load();
                       const auto s = absolute_max_component(beta.load() * c.scattering.load()),
                                  n = absolute_max_component(beta.load() * null);
                       if_(s + n <= 0.f, [&] {
                           beta.store(runes::float3{});
                           break_();
                       });
                       const auto p = s / (s + n);
                       if_else(
                           random(state) < p,
                           [&] {
                               beta.store(
                                   scale(beta.load() * c.scattering.load(), 1.f / (segment.candidate_rate.load() * p)));
                               result.scattered.store(true);
                               result.distance.store(t.load());
                           },
                           [&] {
                               beta.store(scale(beta.load() * null, 1.f / (segment.candidate_rate.load() * (1.f - p))));
                           });
                       check_tracking_weight(beta.load(), invalid);
                   });
        });
    check_tracking_weight(beta.load(), invalid);
    if (radiance && volumes.emissive()) check_tracking_weight(radiance->load(), invalid);
    return result;
}
} // namespace sowilo::dsl::volume
