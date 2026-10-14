#include "volume/vdb/loaders.hpp"
#include "volume/vdb/nano_layout.hpp"
#include "volume/density_grid.hpp"
#include <nanovdb/io/IO.h>
#include <nanovdb/tools/GridValidator.h>
#include <stdexcept>

namespace sowilo {
namespace {
// The upstream validator traverses node pointers. Check their buffer bounds
// first, while each parent (and therefore its child mask/table) is known to fit.
void contains(const void *pointer, std::uint64_t size, const void *buffer, std::uint64_t bytes) {
    const auto p = reinterpret_cast<std::uintptr_t>(pointer);
    const auto first = reinterpret_cast<std::uintptr_t>(buffer);
    if (p < first || p - first > bytes || size > bytes - (p - first) || !nanovdb::isAligned(pointer))
        throw std::runtime_error("NanoVDB node lies outside its grid buffer");
}
template <class Node> void check_children(const Node &node, const void *buffer, std::uint64_t bytes) {
    for (auto it = node.cbeginChild(); it; ++it) {
        const auto *child = &*it;
        contains(child, sizeof(*child), buffer, bytes);
        if constexpr (Node::ChildNodeType::LEVEL > 0) check_children(*child, buffer, bytes);
    }
}
} // namespace

namespace {
template <bool Density> auto load_nvdb(const std::filesystem::path &path, const std::string &name) {
    auto handle = nanovdb::io::readGrid(path.string(), name);
    const auto bytes = handle.bufferSize();
    const auto *grid = handle.grid<float>();
    constexpr auto minimum = sizeof(nanovdb::GridData) + sizeof(nanovdb::TreeData) + sizeof(nanovdb::NanoRoot<float>);
    if (!grid || handle.gridCount() != 1 || bytes < minimum || bytes > nano_layout::max_grid_bytes ||
        grid->gridSize() != bytes || !grid->isValid())
        throw std::runtime_error("NanoVDB input must contain a compatible FP32 grid below 4 GiB");
    const auto *root = static_cast<const nanovdb::NanoRoot<float> *>(grid->tree().getRoot());
    contains(root, sizeof(*root), handle.data(), bytes);
    contains(root, root->memUsage(), handle.data(), bytes);
    check_children(*root, handle.data(), bytes);
    // The pinned full validator forms ranges from null node pointers when no
    // leaves exist. Our bounds traversal also covers empty and tile-only trees;
    // retain the upstream header checks and full checksum for those grids.
    const bool no_leaves = grid->tree().nodeCount(0) == 0;
    const auto mode = no_leaves ? nanovdb::CheckMode::Half : nanovdb::CheckMode::Full;
    if (!nanovdb::tools::isValid(grid, mode, true) ||
        (no_leaves && !nanovdb::tools::validateChecksum(grid, nanovdb::CheckMode::Full)))
        throw std::runtime_error("NanoVDB grid validation failed");

    // Read coefficients directly so large translations do not erase voxel size.
    Mat4 index_to_object;
    const auto &map = grid->map();
    for (unsigned r = 0; r < 3; ++r) {
        for (unsigned c = 0; c < 3; ++c) index_to_object(r, c) = float(map.mMatD[3 * r + c]);
        index_to_object(r, 3) = float(map.mVecD[r]);
    }
    if constexpr (Density)
        return std::make_shared<DensityGrid>(prepare_density_grid(handle, index_to_object));
    else
        return std::make_shared<FieldAsset>(prepare_field_asset(handle, index_to_object));
}
} // namespace
std::shared_ptr<const DensityGrid> load_nvdb_density(const std::filesystem::path &path, const std::string &name) {
    return load_nvdb<true>(path, name);
}
std::shared_ptr<const FieldAsset> load_nvdb_field(const std::filesystem::path &path, const std::string &name) {
    return load_nvdb<false>(path, name);
}
} // namespace sowilo
