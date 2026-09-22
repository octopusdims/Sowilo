#pragma once
#include "volume/bounds.hpp"
#include <cstdint>
#include <vector>

namespace nanovdb {
class HostBuffer;
template<class BufferT> class GridHandle;
}

namespace sowilo {

struct MajorantNode {
    float maximum{};
    std::uint32_t children{}; // zero for a leaf, otherwise eight consecutive children
    float minimum{}, average{}; // conservative lower bound and control proxy
};
struct DensityGrid {
    std::vector<std::uint32_t> words; // unchanged, contiguous NanoVDB serialization
    std::uint32_t root_byte{};
    Mat4 index_to_object{}, object_to_index{};
    VolumeBounds bounds; // trilinear support in index space, including inactive values
    std::vector<MajorantNode> majorants;
    bool empty() const { return majorants.empty() || majorants.front().maximum == 0.f; }
};

// Accepts an official FP32 conversion or a grid validated by the file importer.
// Checks density semantics and builds conservative trilinear majorants.
DensityGrid prepare_density_grid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle,
                                 const Mat4 &index_to_object);
} // namespace sowilo
