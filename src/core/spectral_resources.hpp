#pragma once

#include "core/runes.hpp"
#include <span>
#include <string_view>

namespace sowilo {

inline constexpr std::string_view spectral_rgb_table_version = "rgb2spec-srgb-64-v1";
inline constexpr std::uint32_t spectral_rgb_table_resolution = 64;

struct SpectralResources {
    runes::ImmutableBuffer<runes::float4> observer; // CIE XYZ and normalized D65 at 5 nm intervals.
    runes::ImmutableBuffer<float> rgb_scale;
    runes::ImmutableBuffer<runes::float3> rgb_coefficients;
};

[[nodiscard]] SpectralResources prepare_spectral_resources(const runes::Device &);

[[nodiscard]] inline runes::ImmutableBuffer<runes::float2>
upload_spectral_curves(const runes::Device &device, std::span<const runes::float2> knots) {
    if (knots.empty()) return {};
    return check_runes(device.create_immutable_buffer<runes::float2>(knots));
}

} // namespace sowilo
