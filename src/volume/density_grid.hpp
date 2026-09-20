#pragma once
#include "core/math.hpp"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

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

// Validates every address and stored density before this buffer can reach a device.
// Only our FP32 conversion is accepted; this is not an external .nvdb file API.
DensityGrid prepare_density_grid(std::span<const std::byte> bytes, const Mat4 &index_to_object);
std::shared_ptr<const DensityGrid> load_vdb_density(const std::filesystem::path &path,
                                                 const std::string &grid_name = "density");
bool openvdb_enabled();

} // namespace sowilo
