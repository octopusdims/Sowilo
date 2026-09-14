#pragma once
#include "sampler/pcg.hpp"
#include <runes/dsl.hpp>
#include <array>

namespace sowilo::gpu {
class PathSampler {
    runes::UInt state_;
public:
    PathSampler(runes::UInt seed, runes::UInt pixel, runes::UInt sample)
        : state_{sampling::path_seed(seed, pixel, sample)} {}
    [[nodiscard]] runes::Float next() {
        return runes::cast<float>(sampling::pcg_step(state_) >> 8u) * 0x1p-24f;
    }
    [[nodiscard]] std::array<runes::Float, sampling::bounce_dimensions> bounce() {
        // Braced initialization evaluates left to right and takes numeric snapshots.
        return {next(), next(), next(), next(), next(), next(), next()};
    }
};
} // namespace sowilo::gpu
