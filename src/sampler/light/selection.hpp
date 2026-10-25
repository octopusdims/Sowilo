#pragma once

#include "sampler/light/sampler.hpp"
#include "sampler/light/uniform.hpp"
#include "sampler/light/power.hpp"
#include "sampler/light/bvh.hpp"
#include <type_traits>

namespace sowilo::dsl {
struct SelectedLight {
    UInt id;
    Float pmf;
};

inline SelectedLight sample_light_source(const PreparedLightSampler &sampler, V3 position, U raw) {
    if (!sampler.count) return {UInt{invalid_light_id}, Float{0.f}};
    return std::visit(
        [&](const auto &distribution) -> SelectedLight {
            using Distribution = std::decay_t<decltype(distribution)>;
            if constexpr (std::is_same_v<Distribution, UniformLightDistribution>)
                return {select_uniform_light(sampler.count, raw), Float{1.f / sampler.count}};
            else if constexpr (std::is_same_v<Distribution, PowerLightDistribution>) {
                const auto id = light_sampler_detail::sample_power_light(distribution, raw);
                return {id, Float{distribution.pmf->read(id)}};
            } else {
                const auto selected = light_sampler_detail::sample_bvh_light(distribution, position, raw);
                return {selected.first, selected.second};
            }
        },
        sampler.distribution);
}

inline Float light_source_pmf(const PreparedLightSampler &sampler, U id, V3 position) {
    Var<float> probability = 0.f;
    if (!sampler.count) return probability.load();
    if_(id < sampler.count, [&] {
        std::visit(
            [&](const auto &distribution) {
                using Distribution = std::decay_t<decltype(distribution)>;
                if constexpr (std::is_same_v<Distribution, UniformLightDistribution>)
                    probability.store(1.f / sampler.count);
                else if constexpr (std::is_same_v<Distribution, PowerLightDistribution>)
                    probability.store(distribution.pmf->read(id));
                else
                    probability.store(light_sampler_detail::bvh_light_pmf(distribution, id, position));
            },
            sampler.distribution);
    });
    return probability.load();
}
} // namespace sowilo::dsl
