#pragma once

#include <runes/runtime.hpp>

namespace sowilo {
struct GpuAreaLights {
    std::uint32_t count{};
    // Only nonblack emitting triangles have records: {instance, primitive}.
    // An instance's first record is ~0u when it has no selected area lights.
    runes::Buffer<runes::uint2> triangles;
    runes::Buffer<std::uint32_t> instance_offsets;
    runes::Buffer<runes::float4> emission; // XYZ radiance, W two-sided flag.
    runes::Buffer<float> inverse_area;
};
} // namespace sowilo
