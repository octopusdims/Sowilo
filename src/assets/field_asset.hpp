#pragma once
#include "core/math.hpp"
#include "assets/vdb/grid_data.hpp"

namespace nanovdb {
class HostBuffer;
template <class BufferT> class GridHandle;
} // namespace nanovdb
namespace sowilo {

// Immutable, device-ready scalar data. Attribute fields need neither finite
// spatial support nor a density hierarchy: background and inactive values count.
struct FieldAsset {
    NanoGridData nano;
    Mat4 index_to_object = runes::identity_matrix<4>(), object_to_index = runes::identity_matrix<4>();
    float background{}, range_min{}, range_max{};
    bool constant() const { return range_min == range_max; }
};

FieldAsset prepare_field_asset(const nanovdb::GridHandle<nanovdb::HostBuffer> &, const Mat4 &index_to_object);

} // namespace sowilo
