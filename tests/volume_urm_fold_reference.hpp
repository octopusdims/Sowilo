#pragma once
#include "volume/unbiased_ray_marching.hpp"

namespace sowilo::gpu::volume {
inline Float3 unbiased_ray_marching_unfolded_reference(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                                       UInt seed, Var<std::uint32_t> &invalid, UInt medium, bool biased,
                                                       UrmWorkspace *workspace,
                                                       TrackingStatistics *statistics = nullptr,
                                                       const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false, QueryRole::Extinction);
    const auto ray = prepared ? prepared->clone() : measure_optical_depth(walker, limit, invalid);
    Var<runes::float3> estimate = runes::float3{1, 1, 1};
    if_(ray.majorant.load() > 0.f, [&] {
        const auto control = ray.residual_mass.load();
        const auto taps = urm_tuple_size(control, biased);
        Var<std::uint32_t> state = seed;
        Var<std::uint32_t> order = 0u;
        if (!biased) order.store(urm_order(state));
        const auto needed = order.load() + 1u;
        auto evaluate = [&] {
            Var<runes::float3> endpoint_difference = runes::float3{};
            if_(taps >= 6u, [&] {
                endpoint_difference.store(urm_endpoint_difference(walker, limit, ray.mean_mass.load(), invalid));
            });
            if (biased) {
                estimate.store(urm_exp(
                    urm_tuple(walker, limit, ray.mean_mass.load(), taps, state, invalid, endpoint_difference.load())));
            } else {
                if_else(
                    order.load() == 0u,
                    [&] {
                        estimate.store(urm_exp(urm_tuple(walker, limit, ray.mean_mass.load(), taps, state, invalid,
                                                         endpoint_difference.load())));
                    },
                    [&] {
                        const auto base = workspace->pixel * workspace->capacity;
                        for_(needed, [&](UInt i) {
                            workspace->samples.write(base + i, urm_tuple(walker, limit, ray.mean_mass.load(), taps,
                                                                         state, invalid, endpoint_difference.load()));
                        });
                        estimate.store(urm_series(*workspace, order.load()));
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
    const auto result = estimate.load() * exponential(ray.homogeneous.load(), Float{1.f});
    check_tracking_weight(result, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
