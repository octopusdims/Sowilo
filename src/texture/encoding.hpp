#pragma once

#include <algorithm>
#include <array>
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

} // namespace sowilo
