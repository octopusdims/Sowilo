#pragma once
#include "sampler/pcg.hpp"
#include <runes/dsl.hpp>
#include <array>

namespace sowilo::gpu {
struct BounceSamples {
    std::array<runes::Float, sampling::bounce_dimensions> values;
    runes::UInt selection_raw;
    [[nodiscard]] const runes::Float &operator[](std::size_t index) const { return values[index]; }
};

class PathSampler {
    runes::UInt state_;
public:
    PathSampler(runes::UInt seed, runes::UInt pixel, runes::UInt sample)
        : state_{sampling::path_seed(seed, pixel, sample)} {}
    [[nodiscard]] runes::Float next() {
        return runes::cast<float>(sampling::pcg_step(state_) >> 8u) * 0x1p-24f;
    }
    [[nodiscard]] BounceSamples bounce() {
        // Retain all 32 source-selection bits without consuming a ninth draw.
        // The remaining seven draws and the existing Float[] sequence keep
        // their order. Source-selection retries use a separate local substream.
        runes::UInt raw = sampling::pcg_step(state_);
        return {{runes::cast<float>(raw >> 8u) * 0x1p-24f,
                 next(), next(), next(), next(), next(), next(), next()}, raw};
    }
};
} // namespace sowilo::gpu
