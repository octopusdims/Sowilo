#pragma once
#include "volume/tracking_common.hpp"
#include "volume/traversal.hpp"

namespace sowilo::gpu::volume {
inline Float3 transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed, UInt &invalid,
                           UInt medium = UInt{0u}) {
    Walker walker(volumes,origin,direction,limit,medium);
    Float3 tr = runes::float3{1,1,1};
    UInt state = seed; Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & (maximum_component(tr) > 0.f); }, [&] {
        const auto segment = walker.interval(t,limit);
        if_(!(segment.end > t), [&] { invalid = 2u; break_(); });
        if_(!segment.heterogeneous, [&] {
            tr = tr * exponential(segment.homogeneous_extinction,segment.end-t);
            t = segment.end; continue_();
        });
        if_(segment.majorant == 0.f, [&] { t = segment.end; continue_(); });
        while_([&] { return (t < segment.end) & (invalid == 0u); }, [&] {
            const auto candidate = next_candidate(t,segment.majorant,state);
            if_(candidate >= segment.end, [&] { t = segment.end; break_(); });
            t = candidate;
            const auto c = walker.coefficients(t);
            check_majorant(c,segment.majorant,invalid);
            if_(invalid != 0u, [&] { break_(); });
            tr = tr * (splat(Float{1.f}) - scale(c.extinction,1.f/segment.majorant));
        });
    });
    return tr;
}
} // namespace sowilo::gpu::volume
