#pragma once

#include "core/pcg.hpp"
#include <runes/dsl.hpp>

namespace sowilo::dsl {

class IndependentSampler {
    runes::Var<std::uint32_t> state_;

  public:
    IndependentSampler(runes::UInt seed, runes::UInt pixel, runes::UInt sample, std::uint32_t high = 0)
        : state_{sampling::sample_seed(seed, pixel, sample)} {
        if (high) state_ = sampling::pcg_hash(runes::UInt{state_ ^ high});
    }
    [[nodiscard]] runes::UInt next_raw() { return sampling::pcg_step(state_); }
};

} // namespace sowilo::dsl
