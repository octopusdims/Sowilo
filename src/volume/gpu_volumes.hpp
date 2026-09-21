#pragma once
#include "volume/medium.hpp"
#include <runes/runtime.hpp>
#include <span>
#include <vector>

namespace sowilo {
class StartupMetrics;

struct GpuVolume {
    Mat4 world_to_local;
    VolumeBounds bounds;
    Vec3 sigma_a{}, sigma_s{};
    float g{}, density_scale = 1.f;
    runes::Buffer<std::uint32_t> density;
    runes::Buffer<runes::uint2> majorants;
    std::uint32_t root_byte{};
    bool grid{};
};
struct GpuVolumes {
    std::vector<GpuVolume> regions;
    std::uint64_t density_bytes{}, majorant_bytes{};
};
// Upload effective regions, sharing buffers for each distinct density asset.
[[nodiscard]] GpuVolumes upload_volumes(const runes::Device &, std::span<const Medium>,
    std::span<const Volume>, StartupMetrics * = nullptr);

} // namespace sowilo
