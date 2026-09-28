#include "volume/density_grid.hpp"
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

[[noreturn]] void bad(const char *message) { throw std::runtime_error(std::string("NanoVDB density: ") + message); }
} // namespace

DensityGrid prepare_density_grid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle, const Mat4 &index_to_object) {
    const auto *source = handle.grid<float>();
    if (!source || handle.gridCount() != 1) bad("expected one FP32 grid");
    const auto size = handle.bufferSize();
    if (size > 0xffffffe0ull) bad("buffer exceeds 32-bit device addressing");
    if (source->tree().root().background() != 0.f) bad("background must be zero");
    DensityGrid result;
    result.index_to_object = index_to_object;
    result.object_to_index = inverse_affine(index_to_object);
    result.hierarchy = build_density_hierarchy(handle);
    result.nano.root_byte = static_cast<std::uint32_t>(reinterpret_cast<const std::byte *>(&source->tree().root()) -
                                                       reinterpret_cast<const std::byte *>(handle.data()));
    result.nano.words.resize(size / sizeof(std::uint32_t));
    std::memcpy(result.nano.words.data(), handle.data(), size);
    return result;
}
} // namespace sowilo
