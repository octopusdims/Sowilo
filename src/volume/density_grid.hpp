#pragma once
#include "volume/vdb/grid_data.hpp"
#include "volume/majorant_tree.hpp"

namespace sowilo {

// A scene density asset pairs serialized voxels with their volume hierarchy.
struct DensityGrid {
    NanoGridData nano;
    Mat4 index_to_object{}, object_to_index{};
    DensityHierarchy hierarchy;
    bool empty() const { return hierarchy.empty(); }
    const VolumeBounds &bounds() const { return hierarchy.bounds; }
    float maximum() const { return empty() ? 0.f : hierarchy.majorants.front().maximum; }
};

// Accepts an official FP32 conversion or a grid validated by the file importer.
// Validates density semantics and prepares storage and the default hierarchy.
DensityGrid prepare_density_grid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle,
                                 const Mat4 &index_to_object);

} // namespace sowilo
