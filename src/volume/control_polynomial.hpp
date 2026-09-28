#pragma once
#include "core/dsl_math.hpp"
#include <array>

namespace sowilo::gpu::volume {
// Cubic extinction in u=(t-begin)/length. Integrate in a local offset to
// avoid subtracting nearly equal quartic antiderivatives on short pieces.
struct ControlPolynomial {
    Float begin = 0.f, length = 1.f;
    std::array<Float3, 4> c{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}},
                            Float3{runes::float3{}}};
    bool varying{};
    Float3 at(F t) const {
        if (!varying) return c[0];
        const auto u = (t - begin) / length;
        return c[0] + scale(c[1] + scale(c[2] + scale(c[3], u), u), u);
    }
    Float3 average(F a, F b) const {
        if (!varying) return c[0];
        const auto u = (a - begin) / length, h = (b - a) / length;
        const auto linear = c[1] + scale(c[2], 2.f * u) + scale(c[3], 3.f * u * u);
        const auto quadratic = c[2] + scale(c[3], 3.f * u);
        return at(a) + scale(linear, .5f * h) + scale(quadratic, h * h / 3.f) + scale(c[3], h * h * h * .25f);
    }
};
} // namespace sowilo::gpu::volume
