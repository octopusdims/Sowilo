#pragma once
#include "core/shader.hpp"

#include "sampler/light/sampler.hpp"
#include "core/dsl_math.hpp"
#include <utility>

namespace sowilo::dsl::light_sampler_detail {
inline Float bvh_importance(const BvhLightDistribution &sampler, UInt node, Float3 position) {
    const auto lower = sampler.lower_power->read(node), upper = sampler.upper->read(node);
    const auto point = position * (1.f / sampler.coordinate_scale);
    const auto axis = [&](Float p, Float lo, Float hi) {
        const auto d = maximum(maximum(lo - p, p - hi), 0.f);
        return d * d;
    };
    const auto distance =
        axis(point.x, lower.x, upper.x) + axis(point.y, lower.y, upper.y) + axis(point.z, lower.z, upper.z);
    return lower.w / maximum(distance, 1e-12f);
}
inline Float bvh_left_probability(const BvhLightDistribution &sampler, UInt node, Float3 position) {
    const auto links = sampler.links->read(node);
    const auto left = links.x, right = links.y;
    Var a = sampler.lower_power->read(left).w, b = sampler.lower_power->read(right).w;
    const auto spatial = [&] {
        a = bvh_importance(sampler, left, position);
        b = bvh_importance(sampler, right, position);
    };
    if (sampler.environment)
        $if (node != sampler.root) {
            spatial();
        }; else
            spatial();
    Var probability = .5f;
    $if (a + b > 0.f) {
        probability = a / (a + b);
    };
    // Both branches remain representable at extreme power/distance ratios.
    return clamp(probability, 0x1p-20f, 1.f - 0x1p-20f);
}
inline std::pair<UInt, Float> sample_bvh_light(const BvhLightDistribution &sampler, Float3 position, UInt raw) {
    Var node = sampler.root;
    Var probability = 1.f, u = sowilo::dsl::unit_float(raw);
    $while (sampler.links->read(node).w == invalid_light_id) {
        const auto links = sampler.links->read(node);
        const auto p = light_sampler_detail::bvh_left_probability(sampler, node, position);
        $if (u < p) {
            probability *= p;
            u /= p;
            node = links.x;
        } $else {
            probability *= 1.f - p;
            u = (u - p) / (1.f - p);
            node = links.y;
        };
        u = clamp(u, 0.f, 0x1.fffffep-1f);
    };
    return {UInt{sampler.links->read(node).w}, probability};
}
inline Float bvh_light_pmf(const BvhLightDistribution &sampler, UInt id, Float3 position) {
    Var probability = 1.f;
    Var node = sampler.leaves->read(id);
    $while (node != sampler.root) {
        const auto parent = sampler.links->read(node).z;
        const auto left = sampler.links->read(parent).x;
        const auto p = bvh_left_probability(sampler, parent, position);
        $if (node == left) {
            probability *= p;
        } $else {
            probability *= 1.f - p;
        };
        node = parent;
    };
    return probability;
}
} // namespace sowilo::dsl::light_sampler_detail
