#pragma once
#include "core/shader.hpp"

#include "sampler/light/sampler.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::dsl::light_sampler_detail {
inline UInt sample_power_light(const PowerLightDistribution &sampler, UInt raw) {
    Var node = sampler.root;
    Var u = sowilo::dsl::unit_float(raw);
    $while (sampler.links->read(node).w == ~0u) {
        const auto links = sampler.links->read(node);
        const auto probability = sampler.left_probability->read(node);
        $if (u < probability) {
            u /= probability;
            node = links.x;
        } $else {
            u = (u - probability) / (1.f - probability);
            node = links.y;
        };
        u = clamp(u, 0.f, 0x1.fffffep-1f);
    };
    return sampler.links->read(node).w;
}
} // namespace sowilo::dsl::light_sampler_detail
