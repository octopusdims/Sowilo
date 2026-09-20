#pragma once
#include "scene/scene.hpp"
#include "core/runes.hpp"
#include <bit>
#include <algorithm>
#include <limits>
#include <map>

namespace sowilo {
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
inline GpuVolumes upload_volumes(const runes::Device &device, const HostScene &scene, StartupMetrics *metrics = nullptr) {
    StartupTimer timer{metrics, "volume_upload"};
    GpuVolumes result;
    std::map<const DensityGrid *, std::pair<runes::Buffer<std::uint32_t>, runes::Buffer<runes::uint2>>> shared;
    double total_bound = 0.;
    for (const auto &region : scene.volumes) {
        if (region.medium_index >= scene.media.size()) throw std::invalid_argument("volume medium index out of range");
        const auto &medium = scene.media[region.medium_index];
        if (medium.kind == MediumKind::Vacuum) continue;
        auto nonnegative = [](Vec3 v) { return finite(v) && v.x >= 0 && v.y >= 0 && v.z >= 0; };
        if (!nonnegative(medium.sigma_a) || !nonnegative(medium.sigma_s) || !finite(medium.sigma_a + medium.sigma_s) ||
            !std::isfinite(medium.g) || std::abs(medium.g) >= 1.f || !std::isfinite(medium.density_scale) || medium.density_scale < 0.f)
            throw std::invalid_argument("volume requires finite nonnegative coefficients and -1 < g < 1");
        const auto sigma_t = medium.sigma_a + medium.sigma_s;
        const auto extinction = std::max({sigma_t.x, sigma_t.y, sigma_t.z});
        if (extinction == 0.f) continue;
        GpuVolume v;
        v.world_to_local = inverse_affine(region.object_to_world);
        v.bounds = region.bounds; v.sigma_a = medium.sigma_a; v.sigma_s = medium.sigma_s; v.g = medium.g;
        v.grid = medium.kind == MediumKind::Grid;
        double bound = extinction;
        if (v.grid) {
            if (!medium.grid) throw std::invalid_argument("grid medium has no density asset");
            const auto &grid = *medium.grid;
            if (grid.empty() || medium.density_scale == 0.f) continue;
            v.world_to_local = grid.object_to_index * v.world_to_local;
            (void)inverse_affine(v.world_to_local);
            v.bounds = grid.bounds; v.root_byte = grid.root_byte; v.density_scale = medium.density_scale;
            bound *= double(grid.majorants.front().maximum) * medium.density_scale;
            auto [it, inserted] = shared.try_emplace(&grid);
            if (inserted) {
                std::vector<runes::uint2> nodes;
                nodes.reserve(grid.majorants.size());
                for (const auto &node : grid.majorants) nodes.push_back({std::bit_cast<std::uint32_t>(node.maximum), node.children});
                // Runes also checks the backend's actual maximum storage-buffer range.
                it->second.first = check_gpu(device.create_buffer<std::uint32_t>(grid.words));
                it->second.second = check_gpu(device.create_buffer<runes::uint2>(nodes));
                result.density_bytes += grid.words.size() * 4;
                result.majorant_bytes += nodes.size() * sizeof(runes::uint2);
            }
            v.density = it->second.first; v.majorants = it->second.second;
        }
        if (!finite(v.bounds.min) || !finite(v.bounds.max) || !(v.bounds.max.x > v.bounds.min.x &&
            v.bounds.max.y > v.bounds.min.y && v.bounds.max.z > v.bounds.min.z))
            throw std::invalid_argument("volume bounds must be finite and have positive extent");
        const auto local_to_world = inverse_affine(v.world_to_local);
        for (unsigned c = 0; c < 8; ++c)
            if (!finite(transform_point(local_to_world,{(c&4)?v.bounds.max.x:v.bounds.min.x,
                (c&2)?v.bounds.max.y:v.bounds.min.y,(c&1)?v.bounds.max.z:v.bounds.min.z})))
                throw std::invalid_argument("volume transform exceeds finite world coordinates");
        total_bound += bound;
        if (!(total_bound < double(std::numeric_limits<float>::max()) / 4.))
            throw std::invalid_argument("overlapping extinction majorants exceed FP32 capacity");
        result.regions.push_back(std::move(v));
    }
    if (metrics) {
        metrics->count("volume_regions", result.regions.size());
        metrics->count("volume_density_bytes", result.density_bytes);
        metrics->count("volume_majorant_bytes", result.majorant_bytes);
    }
    return result;
}
} // namespace sowilo
