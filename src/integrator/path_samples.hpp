#pragma once

#include "sampler/sampler.hpp"
#include <array>

namespace sowilo::path_sampling {

// Path tracing consumes two camera dimensions, then reserves eight dimensions
// before each bounce branches. Unused draws still belong to that bounce.
// Scenes with stochastic coatings additionally reserve independent evaluation
// seeds at the hit and before BSDF sampling; they never reuse direction draws.
inline constexpr std::uint32_t camera_dimensions = 2;
inline constexpr std::uint32_t bounce_dimensions = 8;
enum class BounceDimension : std::uint32_t {
    light_selection, light_index, light_u, light_v, bsdf_component, bsdf_u, bsdf_v, roulette
};

struct BounceSamples {
    std::array<runes::Float, bounce_dimensions> values;
    runes::UInt selection_raw;
    [[nodiscard]] const runes::Float &operator[](std::size_t index) const { return values[index]; }
};

[[nodiscard]] inline BounceSamples sample_bounce(gpu::Sampler &sampler) {
    // Source selection retains all 32 bits of the same first draw. Any rejection
    // retries belong to a separate substream and must not shift path dimensions.
    const auto raw = sampler.next_raw();
    return {{runes::cast<float>(raw >> 8u) * 0x1p-24f,
             sampler.next_1d(), sampler.next_1d(), sampler.next_1d(), sampler.next_1d(),
             sampler.next_1d(), sampler.next_1d(), sampler.next_1d()}, raw};
}

} // namespace sowilo::path_sampling
