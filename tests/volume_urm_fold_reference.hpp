#pragma once
#include "volume/unbiased_ray_marching.hpp"

namespace sowilo::gpu::volume {
inline Float3 unbiased_ray_marching_unfolded_reference(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                    UInt &invalid, UInt medium, bool biased, UrmWorkspace *workspace,
                                    TrackingStatistics *statistics = nullptr,
                                    const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false);
    const auto ray = prepared ? *prepared : measure_optical_depth(walker, limit, invalid);
    Float3 estimate = runes::float3{1, 1, 1};
    if_(ray.majorant > 0.f, [&] {
        const auto control = ray.residual_mass;
        const auto taps = urm_tuple_size(control, biased);
        UInt state = seed;
        UInt order = 0u;
        if (!biased) order = urm_order(state);
        const auto needed = order + 1u;
        auto evaluate = [&] {
            Float3 endpoint_difference = runes::float3{};
            if_(taps >= 6u,
                [&] { endpoint_difference = urm_endpoint_difference(walker, limit, ray.mean_mass, invalid); });
            if (biased) {
                estimate = urm_exp(urm_tuple(walker, limit, ray.mean_mass, taps, state, invalid, endpoint_difference));
            } else {
                if_else(
                    order == 0u,
                    [&] {
                        estimate =
                            urm_exp(urm_tuple(walker, limit, ray.mean_mass, taps, state, invalid, endpoint_difference));
                    },
                    [&] {
                        const auto base = workspace->pixel * workspace->capacity;
                        for_(needed, [&](UInt i) {
                            workspace->samples.write(base + i, urm_tuple(walker, limit, ray.mean_mass, taps, state,
                                                                         invalid, endpoint_difference));
                        });
                        estimate = urm_series(*workspace, order);
                    });
            }
        };
        if (biased)
            evaluate();
        else
            if_else(
                needed > workspace->capacity,
                [&] {
                    const auto previous = workspace->required.read(workspace->pixel);
                    if_(needed > previous, [&] { workspace->required.write(workspace->pixel, needed); });
                },
                evaluate);
    });
    const auto result = estimate * exponential(ray.homogeneous, Float{1.f});
    check_tracking_weight(result, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
