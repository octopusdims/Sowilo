#pragma once
#include <runes/runtime.hpp>
namespace sowilo {
struct EmissionSpectrumResources {
    runes::ImmutableBuffer<runes::uint2> ranges;
    runes::ImmutableBuffer<runes::float2> knots;
};

// Shared physical emission records, also borrowed by area-light sampling.
struct SurfaceEmissionResources {
    std::uint32_t count{};
    runes::ImmutableBuffer<std::uint32_t> instance_offsets;
    runes::ImmutableBuffer<runes::float4> emission; // XYZ radiance, W two-sided flag.
    EmissionSpectrumResources spectra;
    runes::ImmutableBuffer<std::uint32_t> light_links;
};
} // namespace sowilo
