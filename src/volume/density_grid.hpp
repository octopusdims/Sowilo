#pragma once
#include "core/math.hpp"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace nanovdb {
class HostBuffer;
template<class BufferT> class GridHandle;
}

namespace sowilo {

struct VolumeBounds { Vec3 min{}, max{}; };
struct MajorantNode {
    float maximum{};
    std::uint32_t children{}; // zero for a leaf, otherwise eight consecutive children
};
struct DensityGrid {
    std::vector<std::uint32_t> words; // unchanged, contiguous NanoVDB serialization
    std::uint32_t root_byte{};
    Mat4 index_to_object{}, object_to_index{};
    VolumeBounds bounds; // trilinear support in index space, including inactive values
    std::vector<MajorantNode> majorants;
    bool empty() const { return majorants.empty() || majorants.front().maximum == 0.f; }
};

// Accepts an official in-process FP32 conversion, not external serialized bytes.
// Checks density semantics and builds conservative trilinear majorants.
DensityGrid prepare_density_grid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle,
                                 const Mat4 &index_to_object);
std::shared_ptr<const DensityGrid> load_vdb_density(const std::filesystem::path &path,
                                                 const std::string &grid_name = "density");
bool openvdb_enabled();

} // namespace sowilo
