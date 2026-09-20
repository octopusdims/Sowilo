#include "volume/density_grid.hpp"
#include "volume/nano_layout.hpp"
#include <nanovdb/NanoVDB.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <map>
#include <set>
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
struct Block { std::array<int, 3> min, max; float value; };
class Validation {
    std::span<const std::byte> bytes;
    std::map<std::uint32_t, std::uint32_t> occupied;
public:
    std::vector<Block> blocks;
    explicit Validation(std::span<const std::byte> data) : bytes(data) {}
    void range(std::uint64_t p, std::uint64_t size) const {
        if (p > bytes.size() || size > bytes.size() - p) bad("address outside buffer");
    }
    template<class T> T read(std::uint64_t p) const {
        range(p, sizeof(T)); T value; std::memcpy(&value, bytes.data() + p, sizeof(T)); return value;
    }
    void claim(std::uint32_t p, std::uint32_t size) {
        range(p, size);
        if (p % 32) bad("misaligned node");
        auto after = occupied.lower_bound(p);
        if ((after != occupied.end() && std::uint64_t(p) + size > after->first) ||
            (after != occupied.begin() && std::uint64_t(std::prev(after)->first) + std::prev(after)->second > p))
            bad("overlapping or aliased nodes");
        occupied.emplace(p, size);
    }
    std::uint32_t child(std::uint32_t base, std::uint64_t offset_at) const {
        const auto delta = read<std::int64_t>(offset_at);
        // Check using subtraction to avoid overflowing even on hostile serialized offsets.
        if (delta < -std::int64_t(base) || delta > std::int64_t(bytes.size()) - base) bad("invalid relative child offset");
        return static_cast<std::uint32_t>(std::int64_t(base) + delta);
    }
    void value(std::array<int, 3> origin, int dim, float v) {
        if (!std::isfinite(v) || v < 0.f) bad("densities must be finite and nonnegative");
        if (v == 0.f) return;
        Block b{origin, origin, v};
        for (unsigned a = 0; a < 3; ++a) {
            // FP32 must represent the voxel and both neighbours exactly.
            if (origin[a] <= -8388608 || origin[a] >= 8388608 - dim) bad("index coordinates exceed FP32 interpolation capacity");
            --b.min[a]; b.max[a] += dim;
        }
        blocks.push_back(b);
    }
    void node(std::uint32_t p, unsigned level, std::array<int, 3> origin) {
        if (level == 0) {
            claim(p, leaf_size);
            for (unsigned n = 0; n < 512; ++n)
                value({origin[0] + int(n >> 6), origin[1] + int((n >> 3) & 7), origin[2] + int(n & 7)},
                      1, read<float>(p + leaf_values + 4 * n));
            return;
        }
        claim(p, level == 2 ? upper_size : lower_size);
        const unsigned log = level == 2 ? 5 : 4, shift = level == 2 ? 7 : 3;
        const unsigned mask_at = level == 2 ? upper_mask : lower_mask;
        const unsigned table_at = level == 2 ? upper_table : lower_table;
        for (unsigned n = 0; n < (1u << (3 * log)); ++n) {
            const unsigned mask = (1u << log) - 1;
            std::array<int, 3> o{origin[0] + int((n >> (2 * log)) << shift),
                origin[1] + int(((n >> log) & mask) << shift), origin[2] + int((n & mask) << shift)};
            const auto at = p + table_at + 8 * n;
            if ((read<std::uint32_t>(p + mask_at + 4 * (n >> 5)) >> (n & 31)) & 1)
                node(child(p, at), level - 1, o);
            else value(o, 1 << shift, read<float>(at));
        }
    }
};

void build_majorants(DensityGrid &grid, const std::vector<Block> &blocks) {
    if (blocks.empty()) { grid.majorants.push_back({}); return; }
    auto lo = blocks.front().min, hi = blocks.front().max;
    for (const auto &b : blocks) for (unsigned a = 0; a < 3; ++a) {
        lo[a] = std::min(lo[a], b.min[a]); hi[a] = std::max(hi[a], b.max[a]);
    }
    grid.bounds = {{float(lo[0]), float(lo[1]), float(lo[2])}, {float(hi[0]), float(hi[1]), float(hi[2])}};
    unsigned res = 1;
    const int extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    while (res < 128 && res < unsigned(extent)) res *= 2;
    std::vector<float> coarse(res * res * res, 0.f);
    for (const auto &b : blocks) {
        std::array<unsigned, 3> first{}, last{};
        for (unsigned a = 0; a < 3; ++a) {
            // Closed overlap deliberately includes cells touching the interpolation support.
            first[a] = unsigned(std::max(0., std::ceil(double(b.min[a] - lo[a]) * res / (hi[a] - lo[a])) - 1.));
            last[a] = std::min(res - 1, unsigned(double(b.max[a] - lo[a]) * res / (hi[a] - lo[a])));
        }
        for (unsigned x = first[0]; x <= last[0]; ++x)
            for (unsigned y = first[1]; y <= last[1]; ++y)
                for (unsigned z = first[2]; z <= last[2]; ++z) {
                    auto &v = coarse[(x * res + y) * res + z]; v = std::max(v, b.value);
                }
    }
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

DensityGrid prepare_density_grid(std::span<const std::byte> bytes, const Mat4 &index_to_object) {
    if (bytes.size() < grid_size + tree_size + root_size || bytes.size() > 0xffffffe0ull || bytes.size() % 32)
        bad("buffer size is invalid or exceeds 32-bit device addressing");
    Validation v(bytes);
    const auto header = v.read<nanovdb::GridData>(0);
    if ((header.mMagic != NANOVDB_MAGIC_NUMB && header.mMagic != NANOVDB_MAGIC_GRID) ||
        !header.mVersion.isCompatible() || header.mGridType != nanovdb::GridType::Float || header.mGridSize != bytes.size() ||
        header.mGridCount != 1 || header.mGridIndex != 0) bad("unsupported grid header");
    v.claim(0, grid_size + tree_size);
    const auto root = v.child(grid_size, grid_size + 3 * sizeof(std::int64_t));
    const auto count = v.read<std::uint32_t>(root + root_count);
    if (std::uint64_t(root_size) + std::uint64_t(root_tile_size) * count > bytes.size() - root) bad("root table exceeds buffer");
    v.claim(root, root_size + root_tile_size * count);
    if (v.read<float>(root + root_background) != 0.f) bad("background must be zero");
    std::set<std::uint64_t> keys;
    for (unsigned i = 0; i < count; ++i) {
        const auto tile = root + root_size + i * root_tile_size;
        const auto key = v.read<std::uint64_t>(tile);
        if (key & ((1ull << 20) | (1ull << 41) | (3ull << 62))) bad("noncanonical root key");
        if (!keys.insert(key).second) bad("duplicate root key");
        std::array<int, 3> o{};
        for (unsigned a = 0; a < 3; ++a)
            o[a] = std::bit_cast<std::int32_t>(std::uint32_t((key >> (42 - 21 * a)) & 0x1fffff) << 12);
        if (v.read<std::int64_t>(tile + root_child)) v.node(v.child(root, tile + root_child), 2, o);
        else v.value(o, 4096, v.read<float>(tile + root_value));
    }
    DensityGrid result;
    result.root_byte = root; result.index_to_object = index_to_object;
    result.object_to_index = inverse_affine(index_to_object);
    build_majorants(result, v.blocks);
    result.words.resize(bytes.size() / 4);
    std::memcpy(result.words.data(), bytes.data(), bytes.size());
    return result;
}
} // namespace sowilo
