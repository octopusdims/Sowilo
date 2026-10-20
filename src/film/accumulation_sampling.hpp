#pragma once

#include "core/dsl_math.hpp"

namespace sowilo::dsl {
// A normalized two-component sum. The low component survives dispatch and
// replay boundaries; resolving after each batch must not replace this state.
// Requires the Runes default strict arithmetic (fast_math = false).
struct FilmSum {
    Var<runes::float3> sum{runes::float3{}}, residual{runes::float3{}};

    struct Pair {
        Float3 sum, residual;
    };
    [[nodiscard]] static Pair two_sum(V3 a, V3 b) {
        const auto leading = a + b;
        const auto b_rounded = leading - a;
        return {leading, (a - (leading - b_rounded)) + (b - b_rounded)};
    }
    // Full TwoSum handles signed reconstruction filters and cancellation too;
    // FastTwoSum's magnitude precondition is not assumed.
    [[nodiscard]] Bool add(V3 value) {
        const auto leading = two_sum(sum.load(), value);
        const auto next = two_sum(leading.sum, residual.load() + leading.residual);
        const auto valid = numerical_checks ? finite3(next.sum) & finite3(next.residual) : Bool{true};
        if_(valid, [&] {
            sum.store(next.sum);
            residual.store(next.residual);
        });
        return valid;
    }
};
} // namespace sowilo::dsl
