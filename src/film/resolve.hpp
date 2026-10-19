#pragma once
#include <runes/math.hpp>

namespace sowilo::gpu {
// Preserve the accumulated low component and the integer SPP residual.
inline runes::dsl::Float resolve_channel(runes::dsl::Float sum, runes::dsl::Float residual, runes::dsl::Float spp,
                                         runes::dsl::Float spp_residual) {
    const auto quotient = sum / spp;
    const auto remainder = runes::fma(-quotient, spp, sum) + residual - quotient * spp_residual;
    return quotient + remainder / spp;
}
} // namespace sowilo::gpu
