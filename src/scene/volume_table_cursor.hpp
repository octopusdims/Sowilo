#pragma once
#include "core/math.hpp"
#include "scene/volume_arena.hpp"
#include "scene/region.hpp"
#include "light/emitter_distribution.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace sowilo {
// One shared upload cursor. Domain encoders append in caller order and keep
// the existing absolute words/meta/values indices.
using DMatrix = std::array<double, 16>;
using FieldKey = std::pair<const VolumeField *, std::array<float, 16>>;
using MaterialKey = std::pair<const MediumMaterial *, std::array<float, 16>>;
using CellKey = std::tuple<const DensityGrid *, const MediumMaterial *, std::array<float, 4>, double>;
// Extinction rounding and the density precheck share this headroom. A wider
// uploaded bound without the same precheck would overflow FP32.
inline constexpr double coefficient_ulp_margin = 32. * std::numeric_limits<float>::epsilon();
inline std::uint32_t index(std::size_t size) {
    if (size >= volume_table::invalid) throw std::invalid_argument("volume table exceeds 32-bit index capacity");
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
inline Mat4 field_matrix(const FieldBinding &b, const Mat4 &query) {
    return rounded(multiply(multiply(inverse_double(b.asset->index_to_object), inverse_double(b.field_to_material)),
                            double_matrix(query)));
}
inline float upper(double x) {
    if (x == 0.) return 0.f;
    const auto v = std::nextafter(float(x * (1. + coefficient_ulp_margin)), INFINITY);
    if (!std::isfinite(v) || x < 0.) throw std::invalid_argument("volume table extinction bound exceeds FP32 headroom");
    return std::max(v, std::numeric_limits<float>::min());
}
inline float lower(double x) {
    return x <= 0. ? 0.f : std::max(0.f, std::nextafter(float(x * (1. - coefficient_ulp_margin)), 0.f));
}
inline VolumeBounds world_bounds(const DMatrix &local_to_world, VolumeBounds local) {
    std::array<double, 3> lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    std::array<double, 3> magnitude{};
    for (unsigned c = 0; c < 8; ++c) {
        const auto p = volume_corner(local, c);
        for (unsigned r = 0; r < 3; ++r) {
            const double v = local_to_world[r * 4] * p.x + local_to_world[r * 4 + 1] * p.y +
                             local_to_world[r * 4 + 2] * p.z + local_to_world[r * 4 + 3];
            const double terms = std::abs(local_to_world[r * 4] * p.x) + std::abs(local_to_world[r * 4 + 1] * p.y) +
                                 std::abs(local_to_world[r * 4 + 2] * p.z) + std::abs(local_to_world[r * 4 + 3]);
            magnitude[r] = std::max(magnitude[r], terms);
            lo[r] = std::min(lo[r], v);
            hi[r] = std::max(hi[r], v);
        }
    }
    VolumeBounds result;
    float *l[]{&result.min.x, &result.min.y, &result.min.z}, *h[]{&result.max.x, &result.max.y, &result.max.z};
    for (unsigned r = 0; r < 3; ++r) {
        // Local dot/cancellation is performed in FP32. A world corner rounded
        // by one ULP alone is insufficient around translated thin instances.
        // Include an affine-operation envelope before endpoint rounding. Using
        // absolute terms also covers cancellation in rotated/sheared corners.
        constexpr double world_bound_ulps = 8.;
        const auto margin = world_bound_ulps * std::numeric_limits<float>::epsilon() * magnitude[r];
        const double largest = std::numeric_limits<float>::max();
        if (!std::isfinite(lo[r]) || !std::isfinite(hi[r]) || lo[r] < -largest || hi[r] > largest)
            throw std::invalid_argument("volume world bounds exceed FP32");
        const auto a = std::nextafter(float(std::clamp(lo[r] - margin, -largest, largest)), -INFINITY);
        const auto b = std::nextafter(float(std::clamp(hi[r] + margin, -largest, largest)), INFINITY);
        *l[r] = std::isfinite(a) ? a : -std::numeric_limits<float>::max();
        *h[r] = std::isfinite(b) ? b : std::numeric_limits<float>::max();
    }
    if (!finite(result.min) || !finite(result.max)) throw std::invalid_argument("volume world bounds exceed FP32");
    return result;
}
inline std::pair<float, float> ray_error(const Mat4 &world_to_local) {
    const auto local_to_world = inverse_double(world_to_local);
    double inverse_norm = 0., linear_norm = 0., translation_norm = 0.;
    for (unsigned r = 0; r < 3; ++r) {
        double inverse_row = 0., linear_row = 0.;
        for (unsigned c = 0; c < 3; ++c) {
            inverse_row += std::abs(local_to_world[r * 4 + c]);
            linear_row += std::abs(double(world_to_local(r, c)));
        }
        inverse_norm = std::max(inverse_norm, inverse_row);
        linear_norm = std::max(linear_norm, linear_row);
        translation_norm = std::max(translation_norm, std::abs(double(world_to_local(r, 3))));
    }
    // The error of the two affine/vector dot products and local origin+d*t
    // is bounded before applying |A^-1|. Include absolute FP32 flush error,
    // then round both coefficients upwards for native buffer evaluation.
    constexpr double ray_gamma_ulps = 32.;
    constexpr double ray_flush_steps = 32.;
    const double gamma = ray_gamma_ulps * std::numeric_limits<float>::epsilon();
    const double k = gamma * inverse_norm * linear_norm;
    const double bias =
        gamma * inverse_norm * translation_norm + ray_flush_steps * std::numeric_limits<float>::min() * inverse_norm;
    auto ceiling = [](double x) {
        return std::max(std::numeric_limits<float>::min(), std::nextafter(float(x), INFINITY));
    };
    const auto a = ceiling(k), b = ceiling(bias);
    if (!std::isfinite(a) || !std::isfinite(b)) return {0.f, uncullable_ray_bias}; // Uncullable numerical enclosure.
    return {a, b};
}
inline double diameter(const Mat4 &local_to_world, VolumeBounds bounds) {
    const double extent[]{double(bounds.max.x) - bounds.min.x, double(bounds.max.y) - bounds.min.y,
                          double(bounds.max.z) - bounds.min.z};
    double result = 0.;
    for (unsigned c = 0; c < 8; ++c) {
        double length2 = 0.;
        for (unsigned r = 0; r < 3; ++r) {
            double v = 0.;
            for (unsigned a = 0; a < 3; ++a) v += local_to_world(r, a) * extent[a] * ((c & (1u << a)) ? 1. : -1.);
            length2 += v * v;
        }
        result = std::max(result, std::sqrt(length2));
    }
    return result;
}
inline double source_proposal_extent(const Mat4 &local_to_world, VolumeBounds bounds) {
    // Keep the legacy source proposal independent of the control diameter.
    // Sum transformed axis lengths, evaluating in FP64 to avoid FP32 overflow.
    const double extent[]{double(bounds.max.x) - bounds.min.x, double(bounds.max.y) - bounds.min.y,
                          double(bounds.max.z) - bounds.min.z};
    double result = 0.;
    for (unsigned axis = 0; axis < 3; ++axis)
        result +=
            std::hypot(double(local_to_world(0, axis)) * extent[axis], double(local_to_world(1, axis)) * extent[axis],
                       double(local_to_world(2, axis)) * extent[axis]);
    return result;
}

struct VolumeTableCursor {
    HostVolumeTables out;
    std::vector<runes::uint4> region_rows, material_rows, asset_rows, field_rows, emitter_rows;
    std::map<const FieldAsset *, std::uint32_t> assets;
    std::map<FieldKey, std::uint32_t> fields;
    std::map<std::array<std::uint32_t, 4>, std::uint32_t> constants;
    std::map<MaterialKey, std::uint32_t> materials;
    std::map<CellKey, std::pair<std::uint32_t, std::uint32_t>> cells;
    std::vector<std::pair<std::uint32_t, VolumeEmissionProposal>> proposals;
    double total_bound = 0.;
    bool blackbody = false;
    VolumeTableCursor() { out.meta.resize(volume_table::header_rows); }
};

inline unsigned add_matrix(VolumeTableCursor &cursor, const Mat4 &m) {
    const auto base = index(cursor.out.values.size());
    for (unsigned r = 0; r < 3; ++r) cursor.out.values.push_back({m(r, 0), m(r, 1), m(r, 2), m(r, 3)});
    return base;
}
} // namespace sowilo
