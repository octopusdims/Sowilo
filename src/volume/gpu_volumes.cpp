#include "volume/gpu_volumes.hpp"
#include "volume/region.hpp"
#include "core/runes.hpp"
#include "core/startup_metrics.hpp"
#include <bit>
#include <limits>
#include <map>

namespace sowilo {
namespace {
void validate_medium(const Medium &medium) {
    auto nonnegative = [](Vec3 v) { return finite(v) && v.x >= 0 && v.y >= 0 && v.z >= 0; };
    if (!nonnegative(medium.sigma_a) || !nonnegative(medium.sigma_s) || !finite(medium.sigma_a + medium.sigma_s) ||
        !std::isfinite(medium.g) || std::abs(medium.g) >= 1.f || !std::isfinite(medium.density_scale) || medium.density_scale < 0.f)
        throw std::invalid_argument("volume requires finite nonnegative coefficients and -1 < g < 1");
}

struct GridBuffers {
    runes::Buffer<std::uint32_t> density;
    runes::Buffer<runes::uint2> majorants;
};
GridBuffers upload_density(const runes::Device &device, const DensityGrid &grid) {
    std::vector<runes::uint2> nodes;
    nodes.reserve(grid.majorants.size());
    for (const auto &node : grid.majorants)
        nodes.push_back({std::bit_cast<std::uint32_t>(node.maximum), node.children});
    // Runes also checks the backend's actual maximum storage-buffer range.
    auto density = check_gpu(device.create_buffer<std::uint32_t>(grid.words));
    auto majorants = check_gpu(device.create_buffer<runes::uint2>(nodes));
    return {std::move(density), std::move(majorants)};
}
} // namespace

GpuVolumes upload_volumes(const runes::Device &device, std::span<const Medium> media,
                          std::span<const Volume> regions, StartupMetrics *metrics) {
    StartupTimer timer{metrics, "volume_upload"};
    GpuVolumes result;
    std::map<const DensityGrid *, GridBuffers> shared;
    double total_bound = 0.;
    for (const auto &region : regions) {
        if (region.medium_index >= media.size()) throw std::invalid_argument("volume medium index out of range");
        const auto &medium = media[region.medium_index];
        if (medium.kind == MediumKind::Vacuum) continue;
        validate_medium(medium);
        const auto extinction = maximum_extinction(medium);
        if (extinction == 0.f) continue;
        GpuVolume v;
        v.world_to_local = inverse_affine(region.object_to_world);
        v.bounds = region.bounds; v.sigma_a = medium.sigma_a; v.sigma_s = medium.sigma_s; v.g = medium.g;
        v.grid = medium.kind == MediumKind::Grid;
        double bound = extinction;
        if (v.grid) {
            if (!medium.grid) throw std::invalid_argument("grid medium has no density asset");
            const auto &grid = *medium.grid;
            if (!has_volume_density(medium)) continue;
            v.world_to_local = grid.object_to_index * v.world_to_local;
            (void)inverse_affine(v.world_to_local);
            v.bounds = volume_local_bounds(region,medium); v.root_byte = grid.root_byte; v.density_scale = medium.density_scale;
            bound *= double(grid.majorants.front().maximum) * medium.density_scale;
            auto [it, inserted] = shared.try_emplace(&grid);
            if (inserted) {
                it->second = upload_density(device,grid);
                result.density_bytes += grid.words.size() * 4;
                result.majorant_bytes += grid.majorants.size() * sizeof(runes::uint2);
            }
            v.density = it->second.density; v.majorants = it->second.majorants;
        }
        if (!finite(v.bounds.min) || !finite(v.bounds.max) || !(v.bounds.max.x > v.bounds.min.x &&
            v.bounds.max.y > v.bounds.min.y && v.bounds.max.z > v.bounds.min.z))
            throw std::invalid_argument("volume bounds must be finite and have positive extent");
        const auto local_to_world = inverse_affine(v.world_to_local);
        for (unsigned c = 0; c < 8; ++c)
            if (!finite(transform_point(local_to_world,volume_corner(v.bounds,c))))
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
