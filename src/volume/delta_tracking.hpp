#pragma once
#include "volume/tracking_common.hpp"
#include "volume/traversal.hpp"

namespace sowilo::gpu::volume {
struct Collision { Bool scattered = false; Float distance = 0.f; };
inline Collision sample(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                        Float3 &beta, UInt seed, UInt &invalid, UInt medium = UInt{0u}, Float3 *radiance = nullptr,
                        TrackingStatistics *statistics=nullptr) {
    Walker walker(volumes,origin,direction,limit,medium,radiance && volumes.emissive,statistics,false);
    Collision result;
    UInt state = seed; Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & !result.scattered & (maximum_component(beta) > 0.f); }, [&] {
        const auto segment = walker.interval(t,limit);
        if_(!(segment.end > t), [&] { invalid = 2u; break_(); });
        if_(!segment.heterogeneous & (maximum_component(segment.homogeneous_scattering) == 0.f), [&] {
            if (radiance && volumes.emissive)
                *radiance = *radiance + beta*segment.homogeneous_emission*
                    attenuation_integral(segment.homogeneous_extinction,segment.end-t);
            beta = beta * exponential(segment.homogeneous_extinction,segment.end-t);
            t = segment.end; continue_();
        });
        if_(segment.majorant == 0.f, [&] {
            if (radiance && volumes.emissive)
                *radiance = *radiance + scale(beta*segment.homogeneous_emission,segment.end-t);
            t = segment.end; continue_();
        });
        while_([&] { return (t < segment.end) & !result.scattered & (invalid == 0u); }, [&] {
            const auto candidate = next_candidate(t,segment.majorant,state);
            if_(candidate >= segment.end, [&] { t = segment.end; break_(); });
            t = candidate;
            const auto c = walker.coefficients(t);
            check_majorant(c,segment.majorant,invalid);
            if_(invalid != 0u, [&] { break_(); });
            // A Poisson candidate estimates the source integral before choosing
            // scattering/null continuation, including absorption-only sources.
            if (radiance && volumes.emissive) *radiance = *radiance + scale(beta*c.emission,1.f/segment.majorant);
            const auto null = splat(segment.majorant) - c.extinction;
            const auto s = maximum_component(beta*c.scattering), n = maximum_component(beta*null);
            if_(s+n <= 0.f, [&] { beta = runes::float3{}; break_(); });
            const auto p = s/(s+n);
            if_else(random(state) < p, [&] {
                beta = scale(beta*c.scattering,1.f/(segment.majorant*p));
                result.scattered = true; result.distance = t;
            }, [&] { beta = scale(beta*null,1.f/(segment.majorant*(1.f-p))); });
            if_(!finite3(beta), [&] { invalid = 2u; });
        });
    });
    return result;
}
} // namespace sowilo::gpu::volume
