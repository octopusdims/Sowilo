#pragma once

#include "light/light_sampler.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::gpu::light_sampler_detail {
inline UInt sample_power_light(const GpuPowerLightSampler &sampler, U raw) {
    UInt node = sampler.root;
    Float u = gpu::unit_float(raw);
    while_([&] { return extract<3>(sampler.links->read(node)) == ~0u; },
           [&] {
               const auto links = sampler.links->read(node);
               const auto probability = sampler.left_probability->read(node);
               if_else(
                   u < probability,
                   [&] {
                       u = u / probability;
                       node = extract<0>(links);
                   },
                   [&] {
                       u = (u - probability) / (1.f - probability);
                       node = extract<1>(links);
                   });
               u = clamp(u, 0.f, 0x1.fffffep-1f);
           });
    return extract<3>(sampler.links->read(node));
}
} // namespace sowilo::gpu::light_sampler_detail
