#pragma once

#include <runes/runtime.hpp>

namespace sowilo {
struct GpuAreaLights {
    std::uint32_t count{};
    // Area indices map to GpuScene's flattened world triangles. Emission and
    // inverse_area are indexed by global triangle, independently of selection.
    runes::Buffer<std::uint32_t> triangles;
    runes::Buffer<runes::float4> emission; // XYZ radiance, W two-sided flag.
    runes::Buffer<float> inverse_area;
};
} // namespace sowilo
