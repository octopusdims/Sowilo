#pragma once
#include "medium/bounds.hpp"
#include "medium/control_settings.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace nanovdb {
class HostBuffer;
template <class BufferT> class GridHandle;
} // namespace nanovdb

namespace sowilo {
struct NanoGridData;

inline constexpr unsigned octree_child_count = 8;
struct MajorantNode {
    float maximum{};
    std::uint32_t children{};   // zero for a leaf, otherwise octree_child_count consecutive children
    float minimum{}, average{}; // conservative lower bound and control proxy
};
struct DensityHierarchy {
    VolumeBounds bounds; // Control-tree extent in index space; may pad trilinear support.
    std::vector<MajorantNode> majorants;
    bool empty() const { return majorants.empty() || majorants.front().maximum == 0.f; }
};

// Validate density semantics and build conservative bounds over the source grid.
DensityHierarchy build_density_hierarchy(const nanovdb::GridHandle<nanovdb::HostBuffer> &,
                                         VolumeControlSettings settings = {});

} // namespace sowilo
