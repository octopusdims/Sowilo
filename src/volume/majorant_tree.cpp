#include "volume/majorant_tree.hpp"
#include "volume/vdb/grid_data.hpp"
#include <nanovdb/GridHandle.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace sowilo {
namespace {
[[noreturn]] void bad(const char *message) { throw std::runtime_error(std::string("NanoVDB density: ") + message); }
// 2^23: an interpolation stencil past this index is not an exact FP32 coordinate.
constexpr int fp32_exact_index_limit = 1 << 23;
// Derive origins from root keys and child-table positions. NanoVDB statistics
// can replace an inactive-only node's bbox with an empty box, so its bbox-based
// iterator coordinates do not locate the nonzero inactive density stored there.
template <class Node, class Visit>
void visit_values(const Node &node, const Visit &visit, const nanovdb::Coord &origin = {}) {
    constexpr int dim = [] {
        if constexpr (Node::LEVEL == 0)
            return 1;
        else
            return int(Node::ChildNodeType::DIM);
    }();
    if constexpr (Node::LEVEL == 3) {
        for (auto it = node.cbeginValueAll(); it; ++it) visit(it.getCoord(), dim, *it);
        for (auto it = node.cbeginChild(); it; ++it) visit_values(*it, visit, it.getCoord());
    } else {
        auto coordinate = [&](unsigned position) {
            auto p = Node::OffsetToLocalCoord(position);
            for (unsigned a = 0; a < 3; ++a) p[a] = origin[a] + dim * p[a];
            return p;
        };
        if constexpr (Node::LEVEL == 0) {
            for (unsigned i = 0; i < Node::SIZE; ++i) visit(coordinate(i), dim, node.getValue(i));
        } else {
            for (auto it = node.cbeginValueAll(); it; ++it) visit(coordinate(it.pos()), dim, *it);
            for (auto it = node.cbeginChild(); it; ++it) visit_values(*it, visit, coordinate(it.pos()));
        }
    }
}

MajorantNode bounded_node(float low, float high, double average) {
    constexpr float majorant_ulp_margin = 16.f * std::numeric_limits<float>::epsilon();
    const float bound = high == 0.f ? 0.f : std::nextafter(high * (1.f + majorant_ulp_margin), INFINITY);
    if (!std::isfinite(bound)) bad("density leaves no finite majorant headroom");
    const float minimum = low == 0.f ? 0.f : std::max(0.f, std::nextafter(low * (1.f - majorant_ulp_margin), 0.f));
    return {bound, 0, minimum, float(average)};
}

// Stream source tiles into the octree. Empty space and tile interiors never
// expand into an array of 8^3 cells; only intersecting boundaries are refined.
void build_bounds_majorants(DensityHierarchy &hierarchy, const nanovdb::NanoGrid<float> &source,
                            const nanovdb::Coord &lo, const nanovdb::Coord &hi, unsigned res) {
    struct Statistics {
        float minimum = std::numeric_limits<float>::infinity(), maximum{};
        double sum{};
        std::uint64_t positive_count{};
    };
    std::vector<Statistics> coarse(std::size_t(res) * res * res);
    std::array<std::vector<int>, 3> begin, end;
    for (unsigned a = 0; a < 3; ++a) {
        begin[a].resize(res);
        end[a].resize(res);
        // Mirror FP32 octree split positions, including outward rounding at
        // faces. The integer stencil contains every trilinear corner in a cell.
        auto split = [&](auto &self, unsigned first, unsigned size, float low, float high) -> void {
            if (size > 1) {
                const float mid = (low + high) * .5f;
                if (!(mid > low && mid < high)) bad("super-grid resolution exceeds FP32 coordinate capacity");
                self(self, first, size / 2, low, mid);
                self(self, first + size / 2, size / 2, mid, high);
            } else {
                begin[a][first] = int(std::floor(std::nextafter(low, -std::numeric_limits<float>::infinity())));
                end[a][first] = int(std::ceil(std::nextafter(high, std::numeric_limits<float>::infinity())));
            }
        };
        split(split, 0, res, float(lo[a]), float(hi[a]));
    }
    // Stream values into a bounded coarse grid instead of retaining one temporary
    // block per nonzero voxel. Constant tiles remain constant-size inputs.
    visit_values(source.tree().root(), [&](const nanovdb::Coord &p, int dim, float value) {
        if (value == 0.f) return;
        std::array<unsigned, 3> first{}, last{};
        for (unsigned a = 0; a < 3; ++a) {
            first[a] = unsigned(std::lower_bound(end[a].begin(), end[a].end(), p[a]) - end[a].begin());
            last[a] = unsigned(std::upper_bound(begin[a].begin(), begin[a].end(), p[a] + dim - 1) - begin[a].begin());
        }
        auto count = [&](unsigned a, unsigned cell) {
            return std::uint64_t(std::min(end[a][cell], p[a] + dim - 1) - std::max(begin[a][cell], p[a]) + 1);
        };
        for (unsigned x = first[0]; x < last[0]; ++x)
            for (unsigned y = first[1]; y < last[1]; ++y)
                for (unsigned z = first[2]; z < last[2]; ++z) {
                    auto &v = coarse[(x * res + y) * res + z];
                    const auto n = count(0, x) * count(1, y) * count(2, z);
                    v.minimum = std::min(v.minimum, value);
                    v.maximum = std::max(v.maximum, value);
                    v.positive_count += n;
                    v.sum += double(value) * double(n);
                }
    });
    for (unsigned x = 0; x < res; ++x)
        for (unsigned y = 0; y < res; ++y)
            for (unsigned z = 0; z < res; ++z) {
                auto &v = coarse[(x * res + y) * res + z];
                const auto count = std::uint64_t(end[0][x] - begin[0][x] + 1) *
                                   std::uint64_t(end[1][y] - begin[1][y] + 1) *
                                   std::uint64_t(end[2][z] - begin[2][z] + 1);
                // Unstored background and inactive zero values also belong to the
                // stencil. Counting only positive coverage avoids expanding sparse tiles.
                if (v.positive_count < count) v.minimum = 0.f;
                v.sum /= double(count);
            }
    hierarchy.majorants.push_back({});
    auto build = [&](auto &self, unsigned index, unsigned x, unsigned y, unsigned z, unsigned size) -> void {
        float low = std::numeric_limits<float>::infinity(), high = 0.f;
        double average = 0.;
        bool uniform = true;
        const auto &first_cell = coarse[(x * res + y) * res + z];
        for (unsigned i = x; i < x + size; ++i)
            for (unsigned j = y; j < y + size; ++j)
                for (unsigned k = z; k < z + size; ++k) {
                    const auto &v = coarse[(i * res + j) * res + k];
                    low = std::min(low, v.minimum);
                    high = std::max(high, v.maximum);
                    average += v.sum;
                    uniform &=
                        v.minimum == first_cell.minimum && v.maximum == first_cell.maximum && v.sum == first_cell.sum;
                }
        hierarchy.majorants[index] = bounded_node(low, high, average / (double(size) * size * size));
        if (size == 1 || uniform) return;
        const auto first = static_cast<unsigned>(hierarchy.majorants.size());
        hierarchy.majorants[index].children = first;
        hierarchy.majorants.resize(first + octree_child_count);
        for (unsigned c = 0; c < octree_child_count; ++c)
            self(self, first + c, x + ((c >> 2) & 1) * size / 2, y + ((c >> 1) & 1) * size / 2, z + (c & 1) * size / 2,
                 size / 2);
    };
    build(build, 0, 0, 0, 0, res);
}

void build_majorants(DensityHierarchy &hierarchy, const nanovdb::NanoGrid<float> &source) {
    nanovdb::CoordBBox support;
    visit_values(source.tree().root(), [&](const nanovdb::Coord &p, int dim, float v) {
        if (!std::isfinite(v) || v < 0.f) bad("densities must be finite and nonnegative");
        if (v == 0.f) return;
        for (unsigned a = 0; a < 3; ++a)
            if (p[a] <= -fp32_exact_index_limit || p[a] >= fp32_exact_index_limit - dim)
                bad("index coordinates exceed FP32 interpolation capacity");
        support.expand(p - nanovdb::Coord(1));
        support.expand(p + nanovdb::Coord(dim));
    });
    if (support.empty()) {
        hierarchy.majorants.push_back({});
        return;
    }
    auto lo = support.min(), hi = support.max();
    unsigned res = 1;
    const int extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    // About one coarse cell per eight source voxels, clamped to a power-of-two grid.
    constexpr unsigned coarse_cell_voxels = 8;
    constexpr unsigned coarse_resolution_floor = 4;
    constexpr unsigned coarse_resolution_limit = 128;
    const auto target =
        std::max(coarse_resolution_floor, (unsigned(extent) + coarse_cell_voxels - 1u) / coarse_cell_voxels);
    while (res < coarse_resolution_limit && res < target) res *= 2;
    hierarchy.bounds = {{float(lo[0]), float(lo[1]), float(lo[2])}, {float(hi[0]), float(hi[1]), float(hi[2])}};
    build_bounds_majorants(hierarchy, source, lo, hi, res);
}
} // namespace

DensityHierarchy build_density_hierarchy(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle,
                                         VolumeControlSettings settings) {
    if (settings.kind != VolumeControlKind::Constant || settings.grid != VolumeControlGrid::Bounds)
        throw std::invalid_argument("density hierarchy only supports constant control with bounds cells");
    const auto *source = handle.grid<float>();
    if (!source || handle.gridCount() != 1) bad("expected one FP32 grid");
    if (source->tree().root().background() != 0.f) bad("background must be zero");
    DensityHierarchy result;
    build_majorants(result, *source);
    return result;
}

} // namespace sowilo
