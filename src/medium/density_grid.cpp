#include "medium/density_grid.hpp"
#include "assets/vdb/loaded_grid_source.hpp"
#include <nanovdb/GridHandle.h>
#include <stdexcept>

namespace sowilo {
DensityGrid prepare_density_grid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle, const Mat4 &index_to_object) {
    DensityGrid result;
    static_cast<FieldAsset &>(result) = prepare_field_asset(handle, index_to_object);
    if (result.background != 0.f) throw std::runtime_error("NanoVDB density: background must be zero");
    if (result.range_min < 0.f) throw std::runtime_error("NanoVDB density: values must be nonnegative");
    result.hierarchy = build_density_hierarchy(handle);
    return result;
}

std::shared_ptr<const DensityGrid> make_density_grid(const LoadedScalarGrid &grid) {
    const auto &source = grid.source();
    const auto *scalar = source.handle.grid<float>();
    if (source.openvdb && scalar && scalar->tree().root().background() != 0.f)
        throw std::runtime_error("volume density background must be zero");
    return std::make_shared<const DensityGrid>(prepare_density_grid(source.handle, source.index_to_object));
}
} // namespace sowilo
