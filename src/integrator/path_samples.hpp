#pragma once

#include "sampler/sequence/sampler.hpp"
#include <array>

namespace sowilo::path_sampling {

// Reserve the eight scattering dimensions before each bounce branches.
// Cutout scenes also draw separate camera/bounce and shadow seeds; retries
// use local PCG streams without consuming additional path dimensions.
inline constexpr std::uint32_t camera_dimensions = 2;
inline constexpr std::uint32_t bounce_dimensions = 8;
enum class BounceDimension : std::uint32_t {
    light_selection,
    light_index,
    light_u,
    light_v,
    bsdf_component,
    bsdf_u,
    bsdf_v,
    roulette
};

struct BounceSamples {
    std::array<runes::Float, bounce_dimensions> values;
    runes::UInt selection_raw;
    runes::Var<std::uint32_t> cutout_raw;
    runes::Var<std::uint32_t> shadow_cutout_raw;
    [[nodiscard]] const runes::Float &operator[](std::size_t index) const { return values[index]; }
};

[[nodiscard]] inline BounceSamples sample_bounce(sowilo::dsl::Sampler &sampler, bool cutouts = false) {
    sampler.event("bounce");
    // Source selection retains all 32 bits of the same first draw. Any rejection
    // retries belong to a separate substream and must not shift path dimensions.
    const auto raw = sampler.next_raw();
    BounceSamples result{{sowilo::dsl::unit_float(raw), sampler.next_1d(), sampler.next_1d(), sampler.next_1d(),
                          sampler.next_1d(), sampler.next_1d(), sampler.next_1d(), sampler.next_1d()},
                         raw,
                         runes::UInt{0u},
                         runes::UInt{0u}};
    if (cutouts) {
        sampler.event("cutout");
        result.cutout_raw.store(sampler.next_raw());
        result.shadow_cutout_raw.store(sampler.next_raw());
    }
    return result;
}

} // namespace sowilo::path_sampling
