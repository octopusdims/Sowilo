#pragma once
#include "core/shader.hpp"

#include "core/pcg.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::dsl {

// Exact high half of a uint32 product using only portable uint32 operations.
inline UInt multiply_high(UInt a, UInt b) {
    const auto a0 = a & 0xffffu, a1 = a >> 16u;
    const auto b0 = b & 0xffffu, b1 = b >> 16u;
    const auto low = a0 * b0;
    const auto first = a1 * b0 + (low >> 16u);
    const auto second = a0 * b1 + (first & 0xffffu);
    return a1 * b1 + (first >> 16u) + (second >> 16u);
}

// Integer multiply-high/rejection avoids float bucket rounding. A local PCG
// retry stream preserves the caller's dimension consumption. It supplies
// deterministic pseudorandomness, not independent new entropy.
inline UInt sample_uniform_index(std::uint32_t count, UInt first_raw) {
    if (!count) return UInt{~std::uint32_t{0}};
    const auto threshold = (0u - count) % count;
    Var word = first_raw, local_state = first_raw ^ 0x85ebca6bu;
    Var result = multiply_high(word, UInt{count});
    $while (word * count < threshold) {
        word = sampling::pcg_step(local_state);
        result = multiply_high(word, UInt{count});
    };
    return result;
}
} // namespace sowilo::dsl
