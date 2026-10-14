#include "volume/field_asset.hpp"
#include "volume/vdb/nano_layout.hpp"
#include <nanovdb/GridHandle.h>
#include <bit>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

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

[[noreturn]] void bad(const char *message) { throw std::runtime_error(std::string("NanoVDB field: ") + message); }
template <class Node, class Visit> void visit_values(const Node &node, const Visit &visit) {
    for (auto it = node.cbeginValueAll(); it; ++it) visit(*it);
    if constexpr (Node::LEVEL > 0)
        for (auto it = node.cbeginChild(); it; ++it) visit_values(*it, visit);
}
} // namespace

FieldAsset prepare_field_asset(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle, const Mat4 &index_to_object) {
    const auto *source = handle.grid<float>();
    if (!source || handle.gridCount() != 1) bad("expected one FP32 grid");
    const auto size = handle.bufferSize();
    if (size > nano_layout::max_grid_bytes || size % sizeof(std::uint32_t))
        bad("buffer exceeds 32-bit device addressing");
    FieldAsset result;
    result.index_to_object = index_to_object;
    result.object_to_index = inverse_affine(index_to_object);
    result.background = result.range_min = result.range_max = source->tree().root().background();
    if (!std::isfinite(result.background)) bad("background must be finite");
    visit_values(source->tree().root(), [&](float value) {
        if (!std::isfinite(value)) bad("all voxel and tile values must be finite");
        result.range_min = std::min(result.range_min, value);
        result.range_max = std::max(result.range_max, value);
    });
    result.nano.root_byte = static_cast<std::uint32_t>(reinterpret_cast<const std::byte *>(&source->tree().root()) -
                                                       reinterpret_cast<const std::byte *>(handle.data()));
    result.nano.words.resize(size / sizeof(std::uint32_t));
    std::memcpy(result.nano.words.data(), handle.data(), size);
    return result;
}
} // namespace sowilo
