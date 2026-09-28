#pragma once
#include "volume/bounds.hpp"
#include "core/render_settings.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace nanovdb {
class HostBuffer;
template <class BufferT> class GridHandle;
} // namespace nanovdb

namespace sowilo {
struct NanoGridData;

struct MajorantNode {
    float maximum{};
    std::uint32_t children{};   // zero for a leaf, otherwise eight consecutive children
    float minimum{}, average{}; // conservative lower bound and control proxy
};
struct TrilinearControlNode {
    std::array<float, 8> corners{}; // x*4+y*2+z
    float residual_minimum{}, residual_maximum{};
};
struct DensityHierarchy {
    VolumeBounds bounds; // Control-tree extent in index space; may pad trilinear support.
    std::vector<MajorantNode> majorants;
    std::vector<TrilinearControlNode> controls;
    bool empty() const { return majorants.empty() || majorants.front().maximum == 0.f; }
};

// Validate density semantics and build conservative bounds over the source grid.
DensityHierarchy build_density_hierarchy(const nanovdb::GridHandle<nanovdb::HostBuffer> &,
                                         VolumeControlSettings settings = {});
// Rebuild only acceleration/control data for another super-grid resolution.
DensityHierarchy rebuild_density_hierarchy(const NanoGridData &, VolumeControlSettings);

} // namespace sowilo
