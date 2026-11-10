#pragma once
#include "core/table_encoding.hpp"
#include "medium/density_grid.hpp"
#include "medium/medium.hpp"
#include "medium/local_plan.hpp"
#include "medium/material_record.hpp"
#include <map>
#include <tuple>

namespace sowilo {
using CellKey = std::tuple<const DensityGrid *, const MediumMaterial *, std::array<float, 4>, double, bool>;
struct CellTableCursor {
    HostMediumTables &out;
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

inline std::pair<std::uint32_t, std::uint32_t> encode_density_cells(CellTableCursor cursor, const Medium &m,
                                                                    const MediumLocalPlan &v, double size,
                                                                    ResidualControlFunction residual_control,
                                                                    bool native_extinction = false) {
    if (!residual_control) throw std::invalid_argument("medium cell encoding requires a control policy");
    using namespace volume_table;
    auto &out = cursor.out;
    auto &cells = cursor.cells;
    // Native coefficients have RGB placeholders. Retain a broadband envelope
    // for the region support test; wavelength bounds use the density fields.
    const auto st = native_extinction ? v.sigma_t : volume_extinction(v);
    const CellKey key{m.grid.get(), m.material.get(), {st[0], st[1], st[2], v.density_scale}, size, native_extinction};
    if (const auto found = cells.find(key); found != cells.end()) return found->second;
    const auto &tree = m.grid->hierarchy;
    const auto begin = index(out.cells.size()), count = index(tree.majorants.size());
    out.cells.resize(out.cells.size() + count);
    std::vector<bool> visited(count);
    auto visit = [&](auto &self, unsigned id, double diagonal) -> void {
        if (visited[id]) throw std::invalid_argument("volume arena density hierarchy reuses a child node");
        visited[id] = true;
        const auto &n = tree.majorants[id];
        if (!std::isfinite(n.minimum) || !std::isfinite(n.maximum) || !std::isfinite(n.average) || n.minimum < 0.f ||
            n.average < n.minimum || n.average > n.maximum ||
            (n.children && (n.children <= id || std::uint64_t(n.children) + octree_child_count > count)))
            throw std::invalid_argument("volume arena density hierarchy is invalid");
        const auto lo = v.material ? v.extinction_lower : st, hi = st, proxy = v.material ? v.extinction_average : st;
        const float l[]{lo[0], lo[1], lo[2]}, h[]{hi[0], hi[1], hi[2]}, p[]{proxy[0], proxy[1], proxy[2]};
        MediumCell cell;
        cell.density_upper = n.maximum;
        cell.density_lower = n.minimum;
        cell.density_mean = n.average;
        const bool padded = native_extinction || v.extinction_varying;
        for (unsigned c = 0; c < 3; ++c) {
            const auto low = native_extinction     ? 0.f
                             : v.extinction_varying ? lower(double(n.minimum) * v.density_scale * l[c])
                                                    : h[c] * (n.minimum * v.density_scale);
            const auto high = padded ? upper(double(n.maximum) * v.density_scale * h[c])
                                     : h[c] * (n.maximum * v.density_scale);
            const auto mean = padded
                                  ? std::clamp(float(double(n.average) * v.density_scale * p[c]), low, high)
                                  : h[c] * (n.average * v.density_scale);
            cell.extinction_upper[c] = high;
            cell.extinction_lower[c] = low;
            cell.extinction_mean[c] = mean;
            const double coefficient = double(h[c]) * v.density_scale;
            cell.residual_control[c] =
                float(padded ? residual_control(low, mean, high, diagonal)
                                           : residual_control(n.minimum * coefficient, n.average * coefficient,
                                                              n.maximum * coefficient, diagonal));
        }
        cell.children = n.children;
        out.cells[begin + id] = cell;
        if (n.children)
            for (unsigned c = 0; c < octree_child_count; ++c) self(self, n.children + c, diagonal * .5);
    };
    if (count) visit(visit, 0, size);
    if (std::find(visited.begin(), visited.end(), false) != visited.end())
        throw std::invalid_argument("volume arena density hierarchy contains unreachable nodes");
    const std::pair packed{begin, count};
    cells.emplace(key, packed);
    cursor.cell_bytes += count * (runes::data_layout<MediumCell>().size);
    return packed;
}

inline std::pair<std::uint32_t, std::uint32_t> encode_homogeneous_cell(CellTableCursor cursor, const MediumLocalPlan &v,
                                                                       Vec3 extinction, double size,
                                                                       ResidualControlFunction residual_control) {
    if (!residual_control) throw std::invalid_argument("medium cell encoding requires a control policy");
    using namespace volume_table;
    auto &out = cursor.out;
    const auto cellbase = index(out.cells.size());
    const auto lo = v.material ? v.extinction_lower : extinction;
    const auto mean = v.material ? v.extinction_average : extinction;
    MediumCell cell;
    cell.extinction_upper = extinction;
    cell.density_upper = cell.density_lower = cell.density_mean = 1.f;
    cell.extinction_lower = lo;
    cell.extinction_mean = mean;
    const float lower_channel[]{lo[0], lo[1], lo[2]}, upper_channel[]{extinction[0], extinction[1], extinction[2]},
        mean_channel[]{mean[0], mean[1], mean[2]};
    for (unsigned channel = 0; channel < 3; ++channel)
        cell.residual_control[channel] =
            float(residual_control(lower_channel[channel], mean_channel[channel], upper_channel[channel], size));
    out.cells.push_back(cell);
    cursor.cell_bytes += runes::data_layout<MediumCell>().size;
    return {cellbase, 1};
}
} // namespace sowilo
