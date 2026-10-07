#pragma once
#include "core/dsl_math.hpp"
#include <array>

namespace sowilo::gpu::volume {
// Cubic extinction in u=(t-begin)/length. Integrate in a local offset to
// avoid subtracting nearly equal quartic antiderivatives on short pieces.
struct ControlPolynomial {
    Var<float> begin = 0.f, length = 1.f;
    std::array<Var<runes::float3>, 4> c{runes::float3{}, runes::float3{}, runes::float3{}, runes::float3{}};
    bool varying{};
    void store(const ControlPolynomial &other) {
        begin.store(other.begin.load());
        length.store(other.length.load());
        for (unsigned i = 0; i < 4; ++i) c[i].store(other.c[i].load());
        varying = other.varying;
    }
    ControlPolynomial clone() const {
        ControlPolynomial result;
        result.store(*this);
        return result;
    }
    Float3 at(F t) const {
        if (!varying) return c[0].load();
        const auto u = (t - begin.load()) / length.load();
        return c[0].load() + scale(c[1].load() + scale(c[2].load() + scale(c[3].load(), u), u), u);
    }
    Float3 average(F a, F b) const {
        if (!varying) return c[0].load();
        const auto u = (a - begin.load()) / length.load(), h = (b - a) / length.load();
        const auto linear = c[1].load() + scale(c[2].load(), 2.f * u) + scale(c[3].load(), 3.f * u * u);
        const auto quadratic = c[2].load() + scale(c[3].load(), 3.f * u);
        return at(a) + scale(linear, .5f * h) + scale(quadratic, h * h / 3.f) + scale(c[3].load(), h * h * h * .25f);
    }
};
} // namespace sowilo::gpu::volume
