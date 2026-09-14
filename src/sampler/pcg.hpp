#pragma once

#include <cstdint>

namespace sowilo::sampling {

// PCG RXS-M-XS (32-bit state/output), as evaluated by Jarzynski and Olano,
// "Hash Functions for GPU Rendering", JCGT 9(3), 2020. Unsigned arithmetic wraps.
template<typename U>
[[nodiscard]] auto pcg_step(U &state) {
    state = state * 747796405u + 2891336453u;
    auto word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

template<typename U>
[[nodiscard]] auto pcg_hash(U value) { return pcg_step(value); }

// Ordered mixing keeps the three domains distinct, including pixel/sample 0.
template<typename U>
[[nodiscard]] auto path_seed(U seed, U pixel, U sample) {
    auto mixed = pcg_hash(seed ^ 0xa511e9b3u);
    mixed = pcg_hash(mixed ^ pixel);
    return pcg_hash(mixed ^ sample);
}

class Pcg32 {
    std::uint32_t _state;
public:
    Pcg32(std::uint32_t seed, std::uint32_t pixel, std::uint32_t sample)
        : _state{path_seed(seed, pixel, sample)} {}
    [[nodiscard]] std::uint32_t next_u32() { return pcg_step(_state); }
    [[nodiscard]] float next() { return static_cast<float>(next_u32() >> 8u) * 0x1p-24f; }
};

// Every path consumes two camera dimensions. Each bounce reserves all eight
// dimensions before branching, including draws unused by a particular scene.
inline constexpr std::uint32_t camera_dimensions = 2;
inline constexpr std::uint32_t bounce_dimensions = 8;
enum class BounceDimension : std::uint32_t {
    light_selection, light_index, light_u, light_v, bsdf_component, bsdf_u, bsdf_v, roulette
};

} // namespace sowilo::sampling
