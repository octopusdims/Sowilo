#pragma once
#include "core/constants.hpp"

#include <runes/math/host.hpp>
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sowilo {

using Vec2 = runes::float2;
using Vec3 = runes::float3;
using Mat4 = runes::float4x4;
using runes::abs;
using runes::min;
using runes::max;
using runes::dot;
using runes::cross;
using runes::length;

// Historical light-power coefficients. Keep double arithmetic here; film
// response retains its more precise RGB-to-XYZ matrix coefficients.
constexpr double luminance(Vec3 v) { return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]; }

constexpr bool is_zero(Vec3 v) { return v == Vec3{}; }
inline bool finite(Vec2 a) { return std::isfinite(a[0]) && std::isfinite(a[1]); }
inline bool finite(Vec3 a) { return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]); }
inline bool nonnegative(Vec3 v) { return finite(v) && v[0] >= 0.f && v[1] >= 0.f && v[2] >= 0.f; }
inline bool positive(Vec3 v) { return std::max({v[0], v[1], v[2]}) > 0.f; }
inline Vec3 checked_normalize(Vec3 a) {
    const float norm = length(a);
    if (!(norm > 0.f) || !std::isfinite(norm)) throw std::invalid_argument("cannot normalize invalid vector");
    return a / norm;
}

inline Vec3 transform_vector(const Mat4 &m, Vec3 p) {
    return {m(0, 0) * p[0] + m(0, 1) * p[1] + m(0, 2) * p[2], m(1, 0) * p[0] + m(1, 1) * p[1] + m(1, 2) * p[2],
            m(2, 0) * p[0] + m(2, 1) * p[1] + m(2, 2) * p[2]};
}
inline Vec3 transform_point(const Mat4 &m, Vec3 p) { return transform_vector(m, p) + Vec3{m(0, 3), m(1, 3), m(2, 3)}; }
// Pass the already computed world_to_object inverse; inverse transpose preserves normals
// under nonuniform scale. Geometric normals should still be computed from world vertices.
inline Vec3 transform_normal_unnormalized(const Mat4 &world_to_object, Vec3 n) {
    return {world_to_object(0, 0) * n[0] + world_to_object(1, 0) * n[1] + world_to_object(2, 0) * n[2],
            world_to_object(0, 1) * n[0] + world_to_object(1, 1) * n[1] + world_to_object(2, 1) * n[2],
            world_to_object(0, 2) * n[0] + world_to_object(1, 2) * n[1] + world_to_object(2, 2) * n[2]};
}
inline Vec3 transform_normal(const Mat4 &world_to_object, Vec3 n) {
    return checked_normalize(transform_normal_unnormalized(world_to_object, n));
}
// Device geometry and volume tables store the first three rows explicitly. Never
// reinterpret the column-major public matrix as a packed row-major payload.
inline std::array<runes::float4, 3> pack_affine_rows(const Mat4 &m) {
    return {runes::float4{m(0,0), m(0,1), m(0,2), m(0,3)},
            runes::float4{m(1,0), m(1,1), m(1,2), m(1,3)},
            runes::float4{m(2,0), m(2,1), m(2,2), m(2,3)}};
}
// Determinant of the linear 3x3, evaluated in FP64; translation is ignored.
inline double linear_determinant(const Mat4 &m) {
    const double a = m(0, 0), b = m(0, 1), c = m(0, 2);
    const double d = m(1, 0), e = m(1, 1), f = m(1, 2);
    const double g = m(2, 0), h = m(2, 1), i = m(2, 2);
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

inline Mat4 inverse_affine(const Mat4 &m) {
    for (const auto &column : m.columns) for (float value : column.data)
        if (!std::isfinite(value)) throw std::invalid_argument("transform must be finite");
    if (m(3, 0) != 0.f || m(3, 1) != 0.f || m(3, 2) != 0.f || m(3, 3) != 1.f)
        throw std::invalid_argument("transform must be affine");
    const double a = m(0, 0), b = m(0, 1), c = m(0, 2);
    const double d = m(1, 0), e = m(1, 1), f = m(1, 2);
    const double g = m(2, 0), h = m(2, 1), i = m(2, 2);
    const double det = linear_determinant(m);
    if (det == 0. || !std::isfinite(det)) throw std::invalid_argument("transform must be invertible");
    Mat4 result = runes::identity_matrix<4>();
    result(0, 0) = static_cast<float>((e * i - f * h) / det);
    result(0, 1) = static_cast<float>((c * h - b * i) / det);
    result(0, 2) = static_cast<float>((b * f - c * e) / det);
    result(1, 0) = static_cast<float>((f * g - d * i) / det);
    result(1, 1) = static_cast<float>((a * i - c * g) / det);
    result(1, 2) = static_cast<float>((c * d - a * f) / det);
    result(2, 0) = static_cast<float>((d * h - e * g) / det);
    result(2, 1) = static_cast<float>((b * g - a * h) / det);
    result(2, 2) = static_cast<float>((a * e - b * d) / det);
    const Vec3 translation = -transform_vector(result, {m(0, 3), m(1, 3), m(2, 3)});
    result(0, 3) = translation[0];
    result(1, 3) = translation[1];
    result(2, 3) = translation[2];
    for (const auto &column : result.columns) for (float value : column.data)
        if (!std::isfinite(value)) throw std::invalid_argument("inverse transform exceeds float range");
    return result;
}

} // namespace sowilo
