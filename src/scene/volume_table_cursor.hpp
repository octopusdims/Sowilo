#pragma once
#include "scene/volume_arena.hpp"
#include "scene/region.hpp"
#include "scene/region_plan.hpp"
#include "assets/asset_table.hpp"
#include "field/field_table.hpp"
#include "medium/material_table.hpp"
#include "medium/cell_table.hpp"
#include "light/emitter_table.hpp"

namespace sowilo {
inline VolumeBounds world_bounds(const DMatrix &local_to_world, VolumeBounds local) {
    std::array<double, 3> lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    std::array<double, 3> magnitude{};
    for (unsigned c = 0; c < 8; ++c) {
        const auto p = volume_corner(local, c);
        for (unsigned r = 0; r < 3; ++r) {
            const double v = local_to_world[r * 4] * p[0] + local_to_world[r * 4 + 1] * p[1] +
                             local_to_world[r * 4 + 2] * p[2] + local_to_world[r * 4 + 3];
            const double terms = std::abs(local_to_world[r * 4] * p[0]) + std::abs(local_to_world[r * 4 + 1] * p[1]) +
                                 std::abs(local_to_world[r * 4 + 2] * p[2]) + std::abs(local_to_world[r * 4 + 3]);
            magnitude[r] = std::max(magnitude[r], terms);
            lo[r] = std::min(lo[r], v);
            hi[r] = std::max(hi[r], v);
        }
    }
    VolumeBounds result;
    float *l[]{&result.min[0], &result.min[1], &result.min[2]}, *h[]{&result.max[0], &result.max[1], &result.max[2]};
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
    const double extent[]{double(bounds.max[0]) - bounds.min[0], double(bounds.max[1]) - bounds.min[1],
                          double(bounds.max[2]) - bounds.min[2]};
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
    const double extent[]{double(bounds.max[0]) - bounds.min[0], double(bounds.max[1]) - bounds.min[1],
                          double(bounds.max[2]) - bounds.min[2]};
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
    operator AssetTableCursor() { return {out, asset_rows, assets, out.asset_bytes}; }
    operator FieldTableCursor() { return {out, field_rows, fields, constants, out.field_bytes, *this}; }
    operator MaterialTableCursor() { return {out, material_rows, materials, *this}; }
    operator CellTableCursor() { return {out, cells, out.cell_bytes}; }
    operator EmitterTableCursor() { return {out, proposals, emitter_rows, out.emitter_bytes}; }
    VolumeTableCursor() { out.meta.resize(volume_table::header_rows); }
};

} // namespace sowilo
