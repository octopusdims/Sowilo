#pragma once

#include "core/render_settings.hpp"
#include "light/light_set.hpp"
#include <variant>

namespace sowilo {
struct GpuUniformLightSampler {};
struct GpuPowerLightSampler {
    std::uint32_t root{};
    // Scalar power tree: links are left, right, unused, light ID (~0 internal).
    // PMFs include the same rounded branch probabilities used by sampling.
    runes::Buffer<runes::uint4> links;
    runes::Buffer<float> left_probability, pmf;
};
struct GpuBvhLightSampler {
    std::uint32_t root{};
    bool environment{};
    float coordinate_scale{1.f};
    // Normalized bounds and power; links are left, right, parent, light ID.
    runes::Buffer<runes::float4> lower_power, upper;
    runes::Buffer<runes::uint4> links;
    runes::Buffer<std::uint32_t> leaves;
};
struct GpuLightSampler {
    std::uint32_t count{};
    std::variant<GpuUniformLightSampler, GpuPowerLightSampler, GpuBvhLightSampler> distribution;
};

[[nodiscard]] GpuLightSampler prepare_light_sampler(const runes::Device &, const HostLightSet &, LightSamplerKind);
} // namespace sowilo
