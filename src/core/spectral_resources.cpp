#include "core/spectral_resources.hpp"
#include "core/spectral_curve.hpp"
#include <array>
#include <bit>
#include <iterator>
#include <vector>

namespace sowilo {
namespace {

#include "core/rgb2spec_data.inl"

constexpr auto digit = [] {
    std::array<std::uint32_t, 128> values{};
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::uint32_t i = 0; i < alphabet.size(); ++i) values[alphabet[i]] = i;
    return values;
}();

const std::vector<runes::float3> &coefficients() {
    // 16 Base64 characters encode three packed little-endian FP32 coefficients.
    // Encoding the data in bounded string literals avoids a platform-specific resource file.
    constexpr auto r = spectral_rgb_table_resolution;
    constexpr std::size_t count = 3u * r * r * r;
    constexpr std::size_t chunk_size = 4096;
    static_assert(std::size(rgb2spec_coefficients) * (chunk_size / 16) == count);
    static const auto decoded = [] {
        std::vector<runes::float3> result;
        result.reserve(count);
        for (const char *chunk : rgb2spec_coefficients) {
            for (std::size_t offset = 0; offset < chunk_size; offset += 16) {
                std::array<std::uint32_t, 3> words{};
                std::size_t byte = 0;
                for (std::size_t i = offset; i < offset + 16; i += 4) {
                    const auto code = (digit[chunk[i]] << 18) | (digit[chunk[i + 1]] << 12) |
                                      (digit[chunk[i + 2]] << 6) | digit[chunk[i + 3]];
                    for (unsigned shift : {16u, 8u, 0u}) {
                        words[byte / 4] |= ((code >> shift) & 255u) << (8u * (byte % 4u));
                        ++byte;
                    }
                }
                result.emplace_back(std::bit_cast<float>(words[0]), std::bit_cast<float>(words[1]),
                                    std::bit_cast<float>(words[2]));
            }
        }
        return result;
    }();
    return decoded;
}

std::array<runes::float4, cie.size()> observer_data() {
    static_assert(std::size(rgb2spec_d65) == cie.size());
    SpectralCurve d65;
    d65.knots.reserve(cie.size());
    for (std::size_t i = 0; i < cie.size(); ++i)
        d65.knots.emplace_back(spectral_lambda_min_nm + spectral_cie_step_nm * i, static_cast<float>(rgb2spec_d65[i]));
    const double normalization = spectral_curve_luminance(d65);
    std::array<runes::float4, cie.size()> result{};
    for (std::size_t i = 0; i < cie.size(); ++i)
        result[i] = runes::float4{static_cast<float>(cie[i][0]), static_cast<float>(cie[i][1]),
                                  static_cast<float>(cie[i][2]), static_cast<float>(rgb2spec_d65[i] / normalization)};
    return result;
}

} // namespace

SpectralResources prepare_spectral_resources(const runes::Device &device) {
    static_assert(std::size(rgb2spec_scale) == spectral_rgb_table_resolution);
    constexpr auto opaque = runes::ImmutableBufferPolicy::opaque;
    const auto observer = observer_data();
    return {check_runes(device.create_immutable_buffer<runes::float4>(observer, opaque)),
            check_runes(device.create_immutable_buffer<float>(rgb2spec_scale, opaque)),
            check_runes(device.create_immutable_buffer<runes::float3>(coefficients(), opaque))};
}

} // namespace sowilo
