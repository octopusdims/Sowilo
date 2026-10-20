#pragma once
#include <runes/runtime.hpp>
namespace sowilo {
// Shared physical emission records, also borrowed by area-light sampling.
struct SurfaceEmissionResources {
    std::uint32_t count{};
    runes::Buffer<std::uint32_t> instance_offsets;
    runes::Buffer<runes::float4> emission; // XYZ radiance, W two-sided flag.
};
} // namespace sowilo
