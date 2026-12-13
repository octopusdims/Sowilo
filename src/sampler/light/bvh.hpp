#pragma once

#include "sampler/light/sampler.hpp"
#include "core/dsl_math.hpp"
#include <utility>

namespace sowilo::dsl::light_sampler_detail {
inline Float bvh_importance(const BvhLightDistribution &sampler, U node, V3 position) {
    const auto lower = sampler.lower_power->read(node), upper = sampler.upper->read(node);
    const auto point = scale(position, 1.f / sampler.coordinate_scale);
    const auto axis = [&](F p, F lo, F hi) {
        const auto d = maximum(maximum(lo - p, p - hi), 0.f);
        return d * d;
    };
    const auto distance = axis(point.x, lower.x, upper.x) +
                          axis(point.y, lower.y, upper.y) +
                          axis(point.z, lower.z, upper.z);
    return lower.w / maximum(distance, 1e-12f);
}
inline Float bvh_left_probability(const BvhLightDistribution &sampler, U node, V3 position) {
    const auto links = sampler.links->read(node);
    const auto left = links.x, right = links.y;
    Var<float> a = sampler.lower_power->read(left).w, b = sampler.lower_power->read(right).w;
    const auto spatial = [&] {
        a.store(bvh_importance(sampler, left, position));
        b.store(bvh_importance(sampler, right, position));
    };
    if (sampler.environment)
        if_(node != sampler.root, spatial);
    else
        spatial();
    Var<float> probability = .5f;
    if_(a.load() + b.load() > 0.f, [&] { probability.store(a.load() / (a.load() + b.load())); });
    // Both branches remain representable at extreme power/distance ratios.
    return clamp(probability.load(), 0x1p-20f, 1.f - 0x1p-20f);
}
inline std::pair<UInt, Float> sample_bvh_light(const BvhLightDistribution &sampler, V3 position, U raw) {
    Var<std::uint32_t> node = sampler.root;
    Var<float> probability = 1.f, u = sowilo::dsl::unit_float(raw);
    while_([&] { return sampler.links->read(node.load()).w == invalid_light_id; },
           [&] {
               const auto links = sampler.links->read(node.load());
               const auto p = light_sampler_detail::bvh_left_probability(sampler, node.load(), position);
               if_else(
                   u.load() < p,
                   [&] {
                       probability.store(probability.load() * p);
                       u.store(u.load() / p);
                       node.store(links.x);
                   },
                   [&] {
                       probability.store(probability.load() * (1.f - p));
                       u.store((u.load() - p) / (1.f - p));
                       node.store(links.y);
                   });
               u.store(clamp(u.load(), 0.f, 0x1.fffffep-1f));
           });
    return {UInt{sampler.links->read(node.load()).w}, probability.load()};
}
inline Float bvh_light_pmf(const BvhLightDistribution &sampler, U id, V3 position) {
    Var<float> probability = 1.f;
    Var<std::uint32_t> node = sampler.leaves->read(id);
    while_([&] { return node.load() != sampler.root; },
           [&] {
               const auto parent = sampler.links->read(node.load()).z;
               const auto left = sampler.links->read(parent).x;
               const auto p = bvh_left_probability(sampler, parent, position);
               if_else(
                   node.load() == left, [&] { probability.store(probability.load() * p); },
                   [&] { probability.store(probability.load() * (1.f - p)); });
               node.store(parent);
           });
    return probability.load();
}
} // namespace sowilo::dsl::light_sampler_detail
