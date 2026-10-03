#pragma once

#include "sampling/pcg.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::gpu {
namespace light_sampler_detail {
// Exact high half of a uint32 product using only portable uint32 operations.
inline UInt multiply_high(U a, U b) {
    const auto a0 = a & 0xffffu, a1 = a >> 16u;
    const auto b0 = b & 0xffffu, b1 = b >> 16u;
    const auto low = a0 * b0;
    const auto first = a1 * b0 + (low >> 16u);
    const auto second = a0 * b1 + (first & 0xffffu);
    return a1 * b1 + (first >> 16u) + (second >> 16u);
}
} // namespace light_sampler_detail

// Integer multiply-high/rejection avoids float bucket rounding. A local PCG
// retry stream preserves the caller's dimension consumption. It supplies
// deterministic pseudorandomness, not independent new entropy.
inline UInt select_uniform_light(std::uint32_t count, U first_raw) {
    if (!count) return UInt{~std::uint32_t{0}};
    const auto threshold = (0u - count) % count;
    Var<std::uint32_t> word = first_raw, local_state = first_raw ^ 0x85ebca6bu;
    Var<std::uint32_t> result = light_sampler_detail::multiply_high(word.load(), UInt{count});
    while_([&] { return word.load() * count < threshold; },
           [&] {
               word.store(sampling::pcg_step(local_state));
               result.store(light_sampler_detail::multiply_high(word.load(), UInt{count}));
           });
    return result.load();
}
} // namespace sowilo::gpu
