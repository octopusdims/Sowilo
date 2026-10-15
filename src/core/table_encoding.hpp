#pragma once
#include "core/math.hpp"
#include <runes/math/types.hpp>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sowilo {
struct PackedTableStorage {
    std::vector<std::uint32_t> words;
    std::vector<runes::uint4> meta;
    std::vector<runes::float4> values;
};
using DMatrix = std::array<double, 16>;
inline std::uint32_t index(std::size_t size) {
    if (size >= std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("volume table exceeds 32-bit index capacity");
    return std::uint32_t(size);
}
inline runes::float4 row(Vec3 v, float w = 0.f) { return {v.x, v.y, v.z, w}; }
inline Vec3 midpoint(Vec3 a, Vec3 b) {
    return {float((double(a.x) + b.x) * .5), float((double(a.y) + b.y) * .5), float((double(a.z) + b.z) * .5)};
}
inline bool nonnegative(Vec3 v) { return finite(v) && v.x >= 0.f && v.y >= 0.f && v.z >= 0.f; }
inline bool positive(Vec3 v) { return std::max({v.x, v.y, v.z}) > 0.f; }
inline DMatrix double_matrix(const Mat4 &m) {
    DMatrix result;
    for (unsigned i = 0; i < 16; ++i) result[i] = m.values[i];
    return result;
}
inline DMatrix inverse_double(const Mat4 &m) {
    (void)inverse_affine(m);
    const double a = m(0, 0), b = m(0, 1), c = m(0, 2), d = m(1, 0), e = m(1, 1), f = m(1, 2), g = m(2, 0), h = m(2, 1),
                 i = m(2, 2);
    const double determinant = linear_determinant(m);
    DMatrix result{(e * i - f * h) / determinant,
                   (c * h - b * i) / determinant,
                   (b * f - c * e) / determinant,
                   0,
                   (f * g - d * i) / determinant,
                   (a * i - c * g) / determinant,
                   (c * d - a * f) / determinant,
                   0,
                   (d * h - e * g) / determinant,
                   (b * g - a * h) / determinant,
                   (a * e - b * d) / determinant,
                   0,
                   0,
                   0,
                   0,
                   1};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c0 = 0; c0 < 3; ++c0) result[r * 4 + 3] -= result[r * 4 + c0] * m(c0, 3);
    return result;
}
inline DMatrix multiply(const DMatrix &a, const DMatrix &b) {
    DMatrix result{};
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 4; ++c)
            for (unsigned k = 0; k < 4; ++k) result[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c];
    return result;
}
inline Mat4 rounded(const DMatrix &m) {
    Mat4 result;
    for (unsigned i = 0; i < 16; ++i) result.values[i] = float(m[i]);
    (void)inverse_affine(result);
    return result;
}
inline unsigned add_matrix(PackedTableStorage &out, const Mat4 &m) {
    const auto base = index(out.values.size());
    for (unsigned r = 0; r < 3; ++r) out.values.push_back({m(r, 0), m(r, 1), m(r, 2), m(r, 3)});
    return base;
}
} // namespace sowilo
