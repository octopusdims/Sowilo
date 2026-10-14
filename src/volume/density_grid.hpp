#pragma once
#include "volume/field_asset.hpp"
#include "volume/majorant_tree.hpp"
#include <memory>

namespace sowilo {

// A scene density asset pairs serialized voxels with their volume hierarchy.
struct DensityGrid : FieldAsset {
    DensityHierarchy hierarchy;
    bool empty() const { return hierarchy.empty(); }
    const VolumeBounds &bounds() const { return hierarchy.bounds; }
    float maximum() const { return empty() ? 0.f : hierarchy.majorants.front().maximum; }
};

// Accepts an official FP32 conversion or a grid validated by the file importer.
// Validates density semantics and prepares storage and the default hierarchy.
DensityGrid prepare_density_grid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle, const Mat4 &index_to_object);

class LoadedScalarGrid;
// Density role over a loaded scalar file. The file reader itself stays free of hierarchy.
std::shared_ptr<const DensityGrid> make_density_grid(const LoadedScalarGrid &grid);

} // namespace sowilo
