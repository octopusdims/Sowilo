#pragma once
#include "volume/optical_depth.hpp"

namespace sowilo::gpu::volume {
struct RayMarchingResult {
    Float3 optical_depth = runes::float3{};
    Float3 transmittance = runes::float3{1, 1, 1};
};
inline RayMarchingResult ray_marching(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                      UInt &invalid, UInt medium, unsigned steps, bool jittered,
                                      TrackingStatistics *statistics = nullptr,
                                      const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false);
    const auto ray = prepared ? *prepared : measure_optical_depth(walker, limit, invalid);
    RayMarchingResult result;
    result.optical_depth = ray.homogeneous;
    UInt state = seed;
    if_(ray.heterogeneous_length > 0.f, [&] {
        Float3 estimate = runes::float3{};
        Float offset = .5f;
        if (jittered) offset = open_random(state);
        OpticalDepthCursor cursor;
        for_(steps, [&](UInt i) {
            const auto u = (cast<float>(i) + offset) / float(steps);
            estimate += cursor.sample(walker, limit, ray.heterogeneous_length, u, OpticalDepthMeasure::Length, invalid);
        });
        result.optical_depth += scale(estimate, 1.f / float(steps));
    });
    result.transmittance = exponential(result.optical_depth, Float{1.f});
    check_tracking_weight(result.transmittance, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
