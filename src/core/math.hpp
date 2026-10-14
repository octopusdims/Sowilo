#pragma once
#include "core/constants.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sowilo {

struct Vec2 {
    float x{}, y{};
};
struct Vec3 {
    float x{}, y{}, z{};
};

// Historical light-power coefficients. Keep double arithmetic here; film
// response retains its more precise RGB-to-XYZ matrix coefficients.
constexpr double luminance(Vec3 v) { return .2126 * v.x + .7152 * v.y + .0722 * v.z; }

constexpr bool operator==(Vec3 a, Vec3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
constexpr bool is_zero(Vec3 v) { return v == Vec3{}; }
inline Vec3 abs(Vec3 v) { return {std::abs(v.x), std::abs(v.y), std::abs(v.z)}; }
constexpr Vec3 min(Vec3 a, Vec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
constexpr Vec3 max(Vec3 a, Vec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
constexpr Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
constexpr Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
constexpr Vec2 operator-(Vec2 v) { return {-v.x, -v.y}; }
constexpr Vec2 operator*(Vec2 v, float s) { return {v.x * s, v.y * s}; }
constexpr Vec2 operator*(float s, Vec2 v) { return v * s; }
constexpr Vec2 operator/(Vec2 v, float s) { return v * (1.f / s); }

constexpr Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
constexpr Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
constexpr Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
constexpr Vec3 operator*(Vec3 a, float b) { return {a.x * b, a.y * b, a.z * b}; }
constexpr Vec3 operator*(float a, Vec3 b) { return b * a; }
constexpr Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
constexpr Vec3 operator/(Vec3 a, float b) { return a * (1.f / b); }
constexpr float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
constexpr Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline bool finite(Vec2 a) { return std::isfinite(a.x) && std::isfinite(a.y); }
inline bool finite(Vec3 a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }
inline Vec3 normalize(Vec3 a) {
    const float norm = length(a);
    if (!(norm > 0.f) || !std::isfinite(norm)) throw std::invalid_argument("cannot normalize invalid vector");
    return a / norm;
}

// Row-major matrices multiplying column vectors: p_world = object_to_world * p_object.
struct Mat4 {
    std::array<float, 16> values{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    constexpr float &operator()(unsigned row, unsigned column) { return values[row * 4 + column]; }
    constexpr float operator()(unsigned row, unsigned column) const { return values[row * 4 + column]; }
};
inline Mat4 operator*(const Mat4 &a, const Mat4 &b) {
    Mat4 result;
    result.values.fill(0.f);
    for (unsigned r = 0; r != 4; ++r)
        for (unsigned c = 0; c != 4; ++c)
            for (unsigned k = 0; k != 4; ++k) result(r, c) += a(r, k) * b(k, c);
    return result;
}
inline Vec3 transform_vector(const Mat4 &m, Vec3 p) {
    return {m(0, 0) * p.x + m(0, 1) * p.y + m(0, 2) * p.z, m(1, 0) * p.x + m(1, 1) * p.y + m(1, 2) * p.z,
            m(2, 0) * p.x + m(2, 1) * p.y + m(2, 2) * p.z};
}
inline Vec3 transform_point(const Mat4 &m, Vec3 p) { return transform_vector(m, p) + Vec3{m(0, 3), m(1, 3), m(2, 3)}; }
// Pass the already computed world_to_object inverse; inverse transpose preserves normals
// under nonuniform scale. Geometric normals should still be computed from world vertices.
inline Vec3 transform_normal_unnormalized(const Mat4 &world_to_object, Vec3 n) {
    return {world_to_object(0, 0) * n.x + world_to_object(1, 0) * n.y + world_to_object(2, 0) * n.z,
            world_to_object(0, 1) * n.x + world_to_object(1, 1) * n.y + world_to_object(2, 1) * n.z,
            world_to_object(0, 2) * n.x + world_to_object(1, 2) * n.y + world_to_object(2, 2) * n.z};
}
inline Vec3 transform_normal(const Mat4 &world_to_object, Vec3 n) {
    return normalize(transform_normal_unnormalized(world_to_object, n));
}
// Determinant of the linear 3x3, evaluated in FP64; translation is ignored.
inline double linear_determinant(const Mat4 &m) {
    const double a = m(0, 0), b = m(0, 1), c = m(0, 2);
    const double d = m(1, 0), e = m(1, 1), f = m(1, 2);
    const double g = m(2, 0), h = m(2, 1), i = m(2, 2);
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

inline Mat4 inverse_affine(const Mat4 &m) {
    for (float value : m.values)
        if (!std::isfinite(value)) throw std::invalid_argument("transform must be finite");
    if (m(3, 0) != 0.f || m(3, 1) != 0.f || m(3, 2) != 0.f || m(3, 3) != 1.f)
        throw std::invalid_argument("transform must be affine");
    const double a = m(0, 0), b = m(0, 1), c = m(0, 2);
    const double d = m(1, 0), e = m(1, 1), f = m(1, 2);
    const double g = m(2, 0), h = m(2, 1), i = m(2, 2);
    const double det = linear_determinant(m);
    if (det == 0. || !std::isfinite(det)) throw std::invalid_argument("transform must be invertible");
    Mat4 result;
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
    result(0, 3) = translation.x;
    result(1, 3) = translation.y;
    result(2, 3) = translation.z;
    for (float value : result.values)
        if (!std::isfinite(value)) throw std::invalid_argument("inverse transform exceeds float range");
    return result;
}

} // namespace sowilo
