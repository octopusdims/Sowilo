#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace sowilo {

inline const std::array<float, 256> &srgb_decode_table() {
    static const auto table = [] {
        std::array<float, 256> values{};
        for (unsigned i = 0; i < values.size(); ++i) {
            const float v = i / 255.f;
            values[i] = v <= .04045f ? v / 12.92f : std::pow((v + .055f) / 1.055f, 2.4f);
        }
        return values;
    }();
    return table;
}
inline float decode_byte(std::uint32_t value, bool srgb) {
    return srgb ? srgb_decode_table()[value & 255u] : (value & 255u) / 255.f;
}
inline std::uint32_t encode_byte(float value, bool srgb) {
    value = std::clamp(value, 0.f, 1.f);
    if (srgb) value = value <= .0031308f ? 12.92f * value : 1.055f * std::pow(value, 1.f / 2.4f) - .055f;
    return static_cast<std::uint32_t>(std::clamp(std::lround(value * 255.f), 0l, 255l));
}

// Quantize exactly as encode_byte on this process's floating-point/libm
// implementation. Thresholds are float bit patterns, not an approximate sRGB
// curve. Positive IEEE floats have the same ordering as their unsigned bits.
class ByteQuantizer {
    static constexpr unsigned shift = 16;
    static constexpr std::uint32_t one = 0x3f800000u;
    std::array<std::uint32_t, 255> thresholds_{};
    std::array<std::uint8_t, (one >> shift) + 1> coarse_{};

  public:
    explicit ByteQuantizer(bool srgb) {
        for (unsigned code = 1; code != 256; ++code) {
            std::uint32_t lo = 0, hi = one;
            while (lo < hi) {
                const auto mid = lo + (hi - lo) / 2;
                if (encode_byte(std::bit_cast<float>(mid), srgb) < code)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            thresholds_[code - 1] = lo;
        }
        unsigned code = 0;
        for (unsigned bucket = 0; bucket < coarse_.size(); ++bucket) {
            while (code < 255 && thresholds_[code] <= (bucket << shift)) ++code;
            coarse_[bucket] = static_cast<std::uint8_t>(code);
        }
    }
    [[nodiscard]] std::uint32_t operator()(float value) const {
        if (!(value > 0.f)) return 0;
        if (value >= 1.f) return 255;
        const auto bits = std::bit_cast<std::uint32_t>(value);
        auto code = unsigned(coarse_[bits >> shift]);
        while (code < 255 && bits >= thresholds_[code]) ++code;
        return code;
    }
    [[nodiscard]] const auto &thresholds() const { return thresholds_; }
};

inline const ByteQuantizer &byte_quantizer(bool srgb) {
    static const ByteQuantizer linear(false), nonlinear(true);
    return srgb ? nonlinear : linear;
}

} // namespace sowilo
