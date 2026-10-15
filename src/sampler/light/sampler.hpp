#pragma once

#include "sampler/light/settings.hpp"
#include "light/selection_input.hpp"
#include <runes/runtime.hpp>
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

// BVH preparation requires environment_id to be invalid_light_id or the index
// of an Environment entry. The environment may appear anywhere in the set.
[[nodiscard]] GpuLightSampler prepare_light_sampler(const runes::Device &, const LightSelectionInput &, LightSamplerKind);
} // namespace sowilo
