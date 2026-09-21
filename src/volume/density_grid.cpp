#include "volume/density_grid.hpp"
#include "volume/nano_layout.hpp"
#include <nanovdb/GridHandle.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace sowilo {
namespace {
using namespace nano_layout;
using Root = nanovdb::NanoRoot<float>::DataType;
using Upper = nanovdb::NanoUpper<float>::DataType;
using Lower = nanovdb::NanoLower<float>::DataType;
using Leaf = nanovdb::NanoLeaf<float>::DataType;
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(nanovdb::GridData) == grid_size && sizeof(nanovdb::TreeData) == tree_size);
static_assert(sizeof(Root) == root_size && offsetof(Root, mTableSize) == root_count);
static_assert(offsetof(Root, mBackground) == root_background && sizeof(Root::Tile) == root_tile_size);
static_assert(offsetof(Root::Tile, child) == root_child && offsetof(Root::Tile, value) == root_value);
static_assert(offsetof(Upper, mChildMask) == upper_mask && offsetof(Upper, mTable) == upper_table);
static_assert(offsetof(Lower, mChildMask) == lower_mask && offsetof(Lower, mTable) == lower_table);
static_assert(sizeof(Upper) == upper_size && sizeof(Lower) == lower_size);
static_assert(offsetof(Leaf, mValues) == leaf_values && sizeof(Leaf) == leaf_size);

[[noreturn]] void bad(const char *message) { throw std::runtime_error(std::string("NanoVDB density: ") + message); }
// Derive origins from root keys and child-table positions. NanoVDB statistics
// can replace an inactive-only node's bbox with an empty box, so its bbox-based
// iterator coordinates do not locate the nonzero inactive density stored there.
template<class Node, class Visit>
void visit_values(const Node &node, const Visit &visit, const nanovdb::Coord &origin = {}) {
    constexpr int dim = [] {
        if constexpr (Node::LEVEL == 0) return 1;
        else return int(Node::ChildNodeType::DIM);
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

void build_majorants(DensityGrid &grid, const nanovdb::NanoGrid<float> &source) {
    nanovdb::CoordBBox support;
    visit_values(source.tree().root(), [&](const nanovdb::Coord &p, int dim, float v) {
        if (!std::isfinite(v) || v < 0.f) bad("densities must be finite and nonnegative");
        if (v == 0.f) return;
        for (unsigned a = 0; a < 3; ++a)
            if (p[a] <= -8388608 || p[a] >= 8388608 - dim)
                bad("index coordinates exceed FP32 interpolation capacity");
        support.expand(p - nanovdb::Coord(1));
        support.expand(p + nanovdb::Coord(dim));
    });
    if (support.empty()) { grid.majorants.push_back({}); return; }
    const auto lo = support.min(), hi = support.max();
    grid.bounds = {{float(lo[0]), float(lo[1]), float(lo[2])}, {float(hi[0]), float(hi[1]), float(hi[2])}};
    unsigned res = 1;
    const int extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    while (res < 128 && res < unsigned(extent)) res *= 2;
    std::vector<float> coarse(res * res * res, 0.f);
    // Stream values into a bounded coarse grid instead of retaining one temporary
    // block per nonzero voxel. Constant tiles remain constant-size inputs.
    visit_values(source.tree().root(), [&](const nanovdb::Coord &p, int dim, float value) {
        if (value == 0.f) return;
        std::array<unsigned, 3> first{}, last{};
        for (unsigned a = 0; a < 3; ++a) {
            // Closed overlap includes cells touching the interpolation support.
            first[a] = unsigned(std::max(0., std::ceil(double(p[a] - 1 - lo[a]) * res / (hi[a] - lo[a])) - 1.));
            last[a] = std::min(res - 1, unsigned(double(p[a] + dim - lo[a]) * res / (hi[a] - lo[a])));
        }
        for (unsigned x = first[0]; x <= last[0]; ++x)
            for (unsigned y = first[1]; y <= last[1]; ++y)
                for (unsigned z = first[2]; z <= last[2]; ++z) {
                    auto &v = coarse[(x * res + y) * res + z]; v = std::max(v, value);
                }
    });
    grid.majorants.push_back({});
    auto build = [&](auto &self, unsigned index, unsigned x, unsigned y, unsigned z, unsigned size) -> void {
        float low = std::numeric_limits<float>::infinity(), high = 0.f;
        for (unsigned i = x; i < x + size; ++i) for (unsigned j = y; j < y + size; ++j)
            for (unsigned k = z; k < z + size; ++k) {
                const auto v = coarse[(i * res + j) * res + k]; low = std::min(low, v); high = std::max(high, v);
            }
        const float bound = high == 0.f ? 0.f : std::nextafter(high * (1.f + 16.f * std::numeric_limits<float>::epsilon()),
                                                            std::numeric_limits<float>::infinity());
        if (!std::isfinite(bound)) bad("density leaves no finite majorant headroom");
        grid.majorants[index].maximum = bound;
        if (size == 1 || low == high) return;
        const auto first = static_cast<unsigned>(grid.majorants.size());
        grid.majorants[index].children = first; grid.majorants.resize(first + 8);
        for (unsigned c = 0; c < 8; ++c)
            self(self, first + c, x + ((c >> 2) & 1) * size / 2,
                 y + ((c >> 1) & 1) * size / 2, z + (c & 1) * size / 2, size / 2);
    };
    build(build, 0, 0, 0, 0, res);
}
} // namespace

DensityGrid prepare_density_grid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle,
                                 const Mat4 &index_to_object) {
    const auto *source = handle.grid<float>();
    if (!source || handle.gridCount() != 1) bad("expected one FP32 grid");
    const auto size = handle.bufferSize();
    if (size > 0xffffffe0ull) bad("buffer exceeds 32-bit device addressing");
    if (source->tree().root().background() != 0.f) bad("background must be zero");
    DensityGrid result;
    result.root_byte = static_cast<std::uint32_t>(
        reinterpret_cast<const std::byte *>(&source->tree().root()) -
        reinterpret_cast<const std::byte *>(handle.data()));
    result.index_to_object = index_to_object;
    result.object_to_index = inverse_affine(index_to_object);
    build_majorants(result, *source);
    result.words.resize(size / 4);
    std::memcpy(result.words.data(), handle.data(), size);
    return result;
}
} // namespace sowilo
