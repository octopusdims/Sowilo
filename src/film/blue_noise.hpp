#pragma once

#include <array>
#include <cstdint>

namespace sowilo::blue_noise {
// Original periodic void-and-cluster tile, generated offline with seed 17.
// This fixed 2D ranking is data, not a multi-sample/multi-dimensional sampler.
inline constexpr std::uint32_t size = 64;
inline constexpr std::array<std::uint16_t, size * size> ranks{
#include "film/blue_noise_ranks.inl"
};
[[nodiscard]] constexpr std::uint16_t rank(std::uint32_t x, std::uint32_t y) noexcept {
    return ranks[(y % size) * size + x % size];
}
} // namespace sowilo::blue_noise
