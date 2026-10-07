#pragma once
#include "volume/optical_depth.hpp"

namespace sowilo::gpu::volume {
struct RayMarchingResult {
    Var<runes::float3> optical_depth = runes::float3{};
    Var<runes::float3> transmittance = runes::float3{1, 1, 1};
};
inline RayMarchingResult ray_marching(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                      Var<std::uint32_t> &invalid, UInt medium, unsigned steps, bool jittered,
                                      TrackingStatistics *statistics = nullptr,
                                      const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false, QueryRole::Extinction);
    const auto ray = prepared ? prepared->clone() : measure_optical_depth(walker, limit, invalid);
    RayMarchingResult result;
    result.optical_depth.store(ray.homogeneous.load());
    Var<std::uint32_t> state = seed;
    if_(ray.heterogeneous_length.load() > 0.f, [&] {
        Var<runes::float3> estimate = runes::float3{};
        Var<float> offset = .5f;
        if (jittered) offset.store(open_random(state));
        OpticalDepthCursor cursor;
        for_(steps, [&](UInt i) {
            const auto u = (cast<float>(i) + offset.load()) / float(steps);
            estimate.store(estimate.load() + (cursor.sample(walker, limit, ray.heterogeneous_length.load(), u,
                                                            OpticalDepthMeasure::Length, invalid)));
        });
        result.optical_depth.store(result.optical_depth.load() + (scale(estimate.load(), 1.f / float(steps))));
    });
    result.transmittance.store(exponential(result.optical_depth.load(), Float{1.f}));
    check_tracking_weight(result.transmittance.load(), invalid);
    return result;
}
} // namespace sowilo::gpu::volume
