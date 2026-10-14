#pragma once

#include <cstdint>

namespace sowilo::sampling {

// Preserve the top-24-bit [0,1) conversion independently of state advancement.
[[nodiscard]] constexpr float unit_float(std::uint32_t raw) { return static_cast<float>(raw >> 8u) * 0x1p-24f; }

// PCG RXS-M-XS (32-bit state/output), as evaluated by Jarzynski and Olano,
// "Hash Functions for GPU Rendering", JCGT 9(3), 2020. Unsigned arithmetic wraps.
template <typename U> [[nodiscard]] auto pcg_step(U &state) {
    if constexpr (requires { state.load(); }) {
        const auto next = state.load() * 747796405u + 2891336453u;
        state.store(next);
        const auto word = ((next >> ((next >> 28u) + 4u)) ^ next) * 277803737u;
        return (word >> 22u) ^ word;
    } else {
        state = state * 747796405u + 2891336453u;
        const auto word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }
}

template <typename U> [[nodiscard]] auto pcg_hash(U value) {
    const auto next = value * 747796405u + 2891336453u;
    const auto word = ((next >> ((next >> 28u) + 4u)) ^ next) * 277803737u;
    return (word >> 22u) ^ word;
}

// Ordered mixing keeps the three domains distinct, including pixel/sample 0.
template <typename U> [[nodiscard]] auto sample_seed(U seed, U pixel, U sample) {
    const auto first = pcg_hash(seed ^ 0xa511e9b3u);
    const auto mixed = pcg_hash(first ^ pixel);
    return pcg_hash(mixed ^ sample);
}

class Pcg32 {
    std::uint32_t _state;

  public:
    Pcg32(std::uint32_t seed, std::uint32_t pixel, std::uint32_t sample, std::uint32_t high = 0)
        : _state{sample_seed(seed, pixel, sample)} {
        if (high) _state = pcg_hash(_state ^ high);
    }
    [[nodiscard]] std::uint32_t next_u32() { return pcg_step(_state); }
    [[nodiscard]] float next() { return unit_float(next_u32()); }
};

} // namespace sowilo::sampling
