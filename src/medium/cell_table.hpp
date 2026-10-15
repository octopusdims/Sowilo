#pragma once
#include "scene/volume_table_cursor.hpp"
#include "transport/residual_control.hpp"

namespace sowilo {
inline std::pair<std::uint32_t, std::uint32_t> encode_density_cells(VolumeTableCursor &cursor, const Medium &m, const VolumeRegionPlan &v, double size) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &cells = cursor.cells;
    const auto st = volume_extinction(v);
    const CellKey key{m.grid.get(), m.material.get(), {st.x, st.y, st.z, v.density_scale}, size};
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
        const float l[]{lo.x, lo.y, lo.z}, h[]{hi.x, hi.y, hi.z}, p[]{proxy.x, proxy.y, proxy.z};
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
    out.cell_bytes += count * (sizeof(runes::uint4) + cell_value_stride * sizeof(runes::float4));
    return packed;
}

inline std::pair<std::uint32_t, std::uint32_t> encode_homogeneous_cell(VolumeTableCursor &cursor, const VolumeRegionPlan &v, const Mat4 &local_to_world, Vec3 extinction) {
    using namespace volume_table;
    auto &out = cursor.out;
    const auto cellbase = index(out.meta.size()), cellvalue = index(out.values.size());
    const auto lo = v.material ? v.extinction_lower : extinction;
    const auto mean = v.material ? v.extinction_average : extinction;
    std::array<runes::float4, cell_value_stride> values{};
    values[cell_extinction_upper] = row(extinction, 1.f);
    values[cell_extinction_lower] = row(lo, 1.f);
    values[cell_extinction_mean] = row(mean, 1.f);
    const float lower_channel[]{lo.x, lo.y, lo.z}, upper_channel[]{extinction.x, extinction.y, extinction.z},
        mean_channel[]{mean.x, mean.y, mean.z};
    const double size = v.unbounded ? 1. : diameter(local_to_world, v.bounds);
    for (unsigned channel = 0; channel < 3; ++channel)
        values[cell_residual_control][channel] =
            float(residual_control(lower_channel[channel], mean_channel[channel], upper_channel[channel], size));
    out.values.insert(out.values.end(), values.begin(), values.end());
    out.meta.push_back({0, cellvalue, 0, 0});
    out.cell_bytes += sizeof(runes::uint4) + cell_value_stride * sizeof(runes::float4);
    return {cellbase, 1};
}
} // namespace sowilo
