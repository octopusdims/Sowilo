#pragma once
#include "assets/vdb/loaded_grid.hpp"
#include <nanovdb/GridHandle.h>

namespace sowilo {
struct LoadedScalarGrid::Source {
    nanovdb::GridHandle<nanovdb::HostBuffer> handle;
    Mat4 index_to_object = runes::identity_matrix<4>();
    bool openvdb = false;
    mutable std::shared_ptr<const FieldAsset> asset;
};
inline std::shared_ptr<const FieldAsset> LoadedScalarGrid::asset() const {
    if (!source_->asset)
        source_->asset =
            std::make_shared<const FieldAsset>(prepare_field_asset(source_->handle, source_->index_to_object));
    return source_->asset;
}
inline const LoadedScalarGrid::Source &LoadedScalarGrid::source() const { return *source_; }
} // namespace sowilo
