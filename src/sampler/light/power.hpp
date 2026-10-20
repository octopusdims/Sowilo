#pragma once

#include "sampler/light/sampler.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::dsl::light_sampler_detail {
inline UInt sample_power_light(const PowerLightDistribution &sampler, U raw) {
    Var<std::uint32_t> node = sampler.root;
    Var<float> u = sowilo::dsl::unit_float(raw);
    while_([&] { return extract<3>(sampler.links->read(node.load())) == ~0u; },
           [&] {
               const auto links = sampler.links->read(node.load());
               const auto probability = sampler.left_probability->read(node.load());
               if_else(
                   u.load() < probability,
                   [&] {
                       u.store(u.load() / probability);
                       node.store(extract<0>(links));
                   },
                   [&] {
                       u.store((u.load() - probability) / (1.f - probability));
                       node.store(extract<1>(links));
                   });
               u.store(clamp(u.load(), 0.f, 0x1.fffffep-1f));
           });
    return extract<3>(sampler.links->read(node.load()));
}
} // namespace sowilo::dsl::light_sampler_detail
