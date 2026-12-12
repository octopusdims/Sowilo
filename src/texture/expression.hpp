#pragma once
#include "texture/graph.hpp"
#include <cmath>

namespace sowilo {
// Host arithmetic for interval bounds and constant evaluation.
inline Vec3 texture_expression(const TextureNode &node, Vec3 a = {}, Vec3 b = {}, Vec3 weight = {}) {
    using enum TextureOperation;
    switch (node.operation) {
    case Constant: return node.value;
    case Scale: return a * b;
    case Add: return a + b;
    case Mix: return a * (1.f - weight[0]) + b * weight[0];
    case Channel: return {a[node.channel], a[node.channel], a[node.channel]};
    case Sqrt: {
        const auto v = std::sqrt(a[0]);
        return {v, v, v};
    }
    case Power:
        for (unsigned c = 0; c != 3; ++c) a[c] = std::pow(a[c], node.value[c]);
        return a;
    case Linearize:
        for (unsigned c = 0; c != 3; ++c) {
            const auto v = a[c];
            a[c] = v <= .04045f ? v / 12.92f : std::pow((v + .055f) / 1.055f, 2.4f);
        }
        return a;
    default: throw std::invalid_argument("texture expression requires an arithmetic node");
    }
}
} // namespace sowilo
