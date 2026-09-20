#pragma once
#include "scene/scene.hpp"
#include "core/runes.hpp"
#include <algorithm>
#include <limits>

namespace sowilo {
struct GpuVolume {
    Mat4 world_to_local;
    VolumeBounds bounds;
    Vec3 sigma_a{}, sigma_s{};
    float g{};
};
struct GpuVolumes {
    std::vector<GpuVolume> regions;
    std::uint64_t density_bytes{}, majorant_bytes{};
};
inline GpuVolumes upload_volumes(const runes::Device &device, const HostScene &scene, StartupMetrics *metrics = nullptr) {
    StartupTimer timer{metrics, "volume_upload"};
    GpuVolumes result;
    double total_bound = 0.;
    for (const auto &region : scene.volumes) {
        if (region.medium_index >= scene.media.size()) throw std::invalid_argument("volume medium index out of range");
        const auto &medium = scene.media[region.medium_index];
        if (medium.kind == MediumKind::Vacuum) continue;
        auto nonnegative = [](Vec3 v) { return finite(v) && v.x >= 0 && v.y >= 0 && v.z >= 0; };
        if (!nonnegative(medium.sigma_a) || !nonnegative(medium.sigma_s) || !finite(medium.sigma_a + medium.sigma_s) ||
            !std::isfinite(medium.g) || std::abs(medium.g) >= 1.f)
            throw std::invalid_argument("volume requires finite nonnegative coefficients and -1 < g < 1");
        const auto sigma_t = medium.sigma_a + medium.sigma_s;
        const auto extinction = std::max({sigma_t.x, sigma_t.y, sigma_t.z});
        if (extinction == 0.f) continue;
        GpuVolume v;
        v.world_to_local = inverse_affine(region.object_to_world);
        v.bounds = region.bounds; v.sigma_a = medium.sigma_a; v.sigma_s = medium.sigma_s; v.g = medium.g;
        if (!finite(v.bounds.min) || !finite(v.bounds.max) || !(v.bounds.max.x > v.bounds.min.x &&
            v.bounds.max.y > v.bounds.min.y && v.bounds.max.z > v.bounds.min.z))
            throw std::invalid_argument("volume bounds must be finite and have positive extent");
        const auto local_to_world = inverse_affine(v.world_to_local);
        for (unsigned c = 0; c < 8; ++c)
            if (!finite(transform_point(local_to_world,{(c&4)?v.bounds.max.x:v.bounds.min.x,
                (c&2)?v.bounds.max.y:v.bounds.min.y,(c&1)?v.bounds.max.z:v.bounds.min.z})))
                throw std::invalid_argument("volume transform exceeds finite world coordinates");
        total_bound += extinction;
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
