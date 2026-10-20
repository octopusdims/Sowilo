#pragma once

#include "film/blue_noise.hpp"
#include <algorithm>
#include <cmath>

namespace sowilo::dither {
// Centered thresholds in code-value space: zero mean, strictly inside (-.5, .5).
// The same table is uploaded once for device display; RGB shares one threshold.
inline constexpr auto thresholds = [] {
    std::array<float, blue_noise::size * blue_noise::size> values{};
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = (static_cast<float>(blue_noise::ranks[i]) + .5f) / static_cast<float>(values.size()) - .5f;
    return values;
}();
[[nodiscard]] constexpr float at(std::uint32_t x, std::uint32_t y) noexcept {
    return thresholds[(y % blue_noise::size) * blue_noise::size + x % blue_noise::size];
}
[[nodiscard]] inline std::uint8_t quantize(float encoded, float threshold) noexcept {
    return static_cast<std::uint8_t>(std::clamp(std::floor(encoded * 255.f + .5f + threshold), 0.f, 255.f));
}
} // namespace sowilo::dither
