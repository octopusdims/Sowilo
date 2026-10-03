#pragma once

#include "sampling/pcg.hpp"
#include <runes/dsl.hpp>

namespace sowilo::gpu {

class IndependentSampler {
    runes::Var<std::uint32_t> state_;

  public:
    IndependentSampler(runes::UInt seed, runes::UInt pixel, runes::UInt sample, std::uint32_t high = 0)
        : state_{sampling::sample_seed(seed, pixel, sample)} {
        if (high) state_.store(sampling::pcg_hash(runes::UInt{state_.load() ^ high}));
    }
    [[nodiscard]] runes::UInt next_raw() { return sampling::pcg_step(state_); }
};

} // namespace sowilo::gpu
