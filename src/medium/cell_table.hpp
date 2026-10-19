#pragma once
#include "core/table_encoding.hpp"
#include "medium/density_grid.hpp"
#include "medium/medium.hpp"
#include "medium/local_plan.hpp"
#include "medium/cell_record.hpp"
#include <map>
#include <tuple>

namespace sowilo {
using CellKey = std::tuple<const DensityGrid *, const MediumMaterial *, std::array<float, 4>, double>;
struct CellTableCursor {
    PackedTableStorage &out;
    std::map<CellKey, std::pair<std::uint32_t, std::uint32_t>> &cells;
    std::uint64_t &cell_bytes;
};
// The scene builder supplies its selected estimator-control policy.
using ResidualControlFunction = double (*)(double, double, double, double);
// Extinction rounding and the density precheck share this headroom. A wider
// uploaded bound without the same precheck would overflow FP32.
inline constexpr double coefficient_ulp_margin = 32. * std::numeric_limits<float>::epsilon();
inline float upper(double x) {
    if (x == 0.) return 0.f;
    const auto v = std::nextafter(float(x * (1. + coefficient_ulp_margin)), INFINITY);
    if (!std::isfinite(v) || x < 0.) throw std::invalid_argument("volume table extinction bound exceeds FP32 headroom");
    return std::max(v, std::numeric_limits<float>::min());
}
inline float lower(double x) {
    return x <= 0. ? 0.f : std::max(0.f, std::nextafter(float(x * (1. - coefficient_ulp_margin)), 0.f));
}

inline std::pair<std::uint32_t, std::uint32_t> encode_density_cells(CellTableCursor cursor, const Medium &m, const MediumLocalPlan &v, double size, ResidualControlFunction residual_control) {
    if (!residual_control) throw std::invalid_argument("medium cell encoding requires a control policy");
    using namespace volume_table;
    auto &out = cursor.out;
    auto &cells = cursor.cells;
    const auto st = volume_extinction(v);
    const CellKey key{m.grid.get(), m.material.get(), {st[0], st[1], st[2], v.density_scale}, size};
    if (const auto found = cells.find(key); found != cells.end()) return found->second;
    const auto &tree = m.grid->hierarchy;
    const auto begin = index(out.meta.size()), count = index(tree.majorants.size());
    out.meta.resize(out.meta.size() + count);
    std::vector<bool> visited(count);
    auto visit = [&](auto &self, unsigned id, double diagonal) -> void {
        if (visited[id]) throw std::invalid_argument("volume arena density hierarchy reuses a child node");
        visited[id] = true;
        const auto &n = tree.majorants[id];
        if (!std::isfinite(n.minimum) || !std::isfinite(n.maximum) || !std::isfinite(n.average) ||
            n.minimum < 0.f || n.average < n.minimum || n.average > n.maximum ||
            (n.children && (n.children <= id || std::uint64_t(n.children) + octree_child_count > count)))
            throw std::invalid_argument("volume arena density hierarchy is invalid");
        const auto lo = v.material ? v.extinction_lower : st, hi = st,
                   proxy = v.material ? v.extinction_average : st;
        const float l[]{lo[0], lo[1], lo[2]}, h[]{hi[0], hi[1], hi[2]}, p[]{proxy[0], proxy[1], proxy[2]};
        std::array<runes::float4, cell_value_stride> values{};
        values[cell_extinction_upper][3] = n.maximum;
        values[cell_extinction_lower][3] = n.minimum;
        values[cell_extinction_mean][3] = n.average;
        for (unsigned c = 0; c < 3; ++c) {
            const auto low = v.extinction_varying ? lower(double(n.minimum) * v.density_scale * l[c])
                                                  : h[c] * (n.minimum * v.density_scale);
            const auto high = v.extinction_varying ? upper(double(n.maximum) * v.density_scale * h[c])
                                                   : h[c] * (n.maximum * v.density_scale);
            const auto mean = v.extinction_varying
                                  ? std::clamp(float(double(n.average) * v.density_scale * p[c]), low, high)
                                  : h[c] * (n.average * v.density_scale);
            values[cell_extinction_upper][c] = high;
            values[cell_extinction_lower][c] = low;
            values[cell_extinction_mean][c] = mean;
            const double coefficient = double(h[c]) * v.density_scale;
            values[cell_residual_control][c] =
                float(v.extinction_varying ? residual_control(low, mean, high, diagonal)
                                           : residual_control(n.minimum * coefficient, n.average * coefficient,
                                                              n.maximum * coefficient, diagonal));
        }
        const auto value = index(out.values.size());
        out.values.insert(out.values.end(), values.begin(), values.end());
        out.meta[begin + id] = {n.children, value, 0u, 0};
        if (n.children)
            for (unsigned c = 0; c < octree_child_count; ++c) self(self, n.children + c, diagonal * .5);
    };
    if (count) visit(visit, 0, size);
    if (std::find(visited.begin(), visited.end(), false) != visited.end())
        throw std::invalid_argument("volume arena density hierarchy contains unreachable nodes");
    const std::pair packed{begin, count};
    cells.emplace(key, packed);
    cursor.cell_bytes += count * (sizeof(runes::uint4) + cell_value_stride * sizeof(runes::float4));
    return packed;
}

inline std::pair<std::uint32_t, std::uint32_t> encode_homogeneous_cell(CellTableCursor cursor, const MediumLocalPlan &v, Vec3 extinction, double size, ResidualControlFunction residual_control) {
    if (!residual_control) throw std::invalid_argument("medium cell encoding requires a control policy");
    using namespace volume_table;
    auto &out = cursor.out;
    const auto cellbase = index(out.meta.size()), cellvalue = index(out.values.size());
    const auto lo = v.material ? v.extinction_lower : extinction;
    const auto mean = v.material ? v.extinction_average : extinction;
    std::array<runes::float4, cell_value_stride> values{};
    values[cell_extinction_upper] = row(extinction, 1.f);
    values[cell_extinction_lower] = row(lo, 1.f);
    values[cell_extinction_mean] = row(mean, 1.f);
    const float lower_channel[]{lo[0], lo[1], lo[2]}, upper_channel[]{extinction[0], extinction[1], extinction[2]},
        mean_channel[]{mean[0], mean[1], mean[2]};
    for (unsigned channel = 0; channel < 3; ++channel)
        values[cell_residual_control][channel] =
            float(residual_control(lower_channel[channel], mean_channel[channel], upper_channel[channel], size));
    out.values.insert(out.values.end(), values.begin(), values.end());
    out.meta.push_back({0, cellvalue, 0, 0});
    cursor.cell_bytes += sizeof(runes::uint4) + cell_value_stride * sizeof(runes::float4);
    return {cellbase, 1};
}
} // namespace sowilo
