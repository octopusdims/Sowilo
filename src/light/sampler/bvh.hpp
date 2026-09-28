#pragma once

#include "light/light_sampler.hpp"
#include "core/dsl_math.hpp"
#include <utility>

namespace sowilo::gpu::light_sampler_detail {
inline Float bvh_importance(const GpuBvhLightSampler &sampler, U node, V3 position) {
    const auto lower = sampler.lower_power->read(node), upper = sampler.upper->read(node);
    const auto point = scale(position, 1.f / sampler.coordinate_scale);
    const auto axis = [&](F p, F lo, F hi) {
        const auto d = maximum(maximum(lo - p, p - hi), 0.f);
        return d * d;
    };
    const auto distance = axis(extract<0>(point), extract<0>(lower), extract<0>(upper)) +
                          axis(extract<1>(point), extract<1>(lower), extract<1>(upper)) +
                          axis(extract<2>(point), extract<2>(lower), extract<2>(upper));
    return extract<3>(lower) / maximum(distance, 1e-12f);
}
inline Float bvh_left_probability(const GpuBvhLightSampler &sampler, U node, V3 position) {
    const auto links = sampler.links->read(node);
    const auto left = extract<0>(links), right = extract<1>(links);
    Float a = extract<3>(sampler.lower_power->read(left)), b = extract<3>(sampler.lower_power->read(right));
    const auto spatial = [&] {
        a = bvh_importance(sampler, left, position);
        b = bvh_importance(sampler, right, position);
    };
    if (sampler.environment)
        if_(node != sampler.root, spatial);
    else
        spatial();
    Float probability = .5f;
    if_(a + b > 0.f, [&] { probability = a / (a + b); });
    // Both branches remain representable at extreme power/distance ratios.
    return clamp(probability, 0x1p-20f, 1.f - 0x1p-20f);
}
inline std::pair<UInt, Float> sample_bvh_light(const GpuBvhLightSampler &sampler, V3 position, U raw) {
    UInt node = sampler.root;
    Float probability = 1.f, u = gpu::unit_float(raw);
    while_([&] { return extract<3>(sampler.links->read(node)) == invalid_light_id; },
           [&] {
               const auto links = sampler.links->read(node);
               const auto p = light_sampler_detail::bvh_left_probability(sampler, node, position);
               if_else(
                   u < p,
                   [&] {
                       probability = probability * p;
                       u = u / p;
                       node = extract<0>(links);
                   },
                   [&] {
                       probability = probability * (1.f - p);
                       u = (u - p) / (1.f - p);
                       node = extract<1>(links);
                   });
               u = clamp(u, 0.f, 0x1.fffffep-1f);
           });
    return {UInt{extract<3>(sampler.links->read(node))}, probability};
}
inline Float bvh_light_pmf(const GpuBvhLightSampler &sampler, U id, V3 position) {
    Float probability = 1.f;
    UInt node = sampler.leaves->read(id);
    while_([&] { return node != sampler.root; },
           [&] {
               const auto parent = extract<2>(sampler.links->read(node));
               const auto left = extract<0>(sampler.links->read(parent));
               const auto p = bvh_left_probability(sampler, parent, position);
               if_else(
                   node == left, [&] { probability = probability * p; },
                   [&] { probability = probability * (1.f - p); });
               node = parent;
           });
    return probability;
}
} // namespace sowilo::gpu::light_sampler_detail
