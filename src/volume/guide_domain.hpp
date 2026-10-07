#pragma once
#include "volume/region.hpp"
#include <array>
#include <limits>
#include <optional>
#include <span>

namespace sowilo {
// A finite cache domain is a proposal choice. Physical support still belongs
// to the region query, and every event outside this box uses the original phase.
// Unbounded boundary media may use a cache inside another finite region's box.
inline std::optional<VolumeBounds> volume_guide_domain(std::span<const Medium> media, std::span<const Volume> regions) {
    std::array<double, 3> low{INFINITY, INFINITY, INFINITY}, high{-INFINITY, -INFINITY, -INFINITY};
    bool found = false;
    for (const auto &region : regions) {
        if (region.medium_index >= media.size()) throw std::invalid_argument("volume guide medium index out of range");
        const auto &medium = media[region.medium_index];
        if (!has_volume_density(medium) || (region.boundary_medium && medium.kind != MediumKind::Grid)) continue;
        const auto extinction = medium.material ? material_extinction_upper(*medium.material) : medium.sigma_s;
        const auto albedo = medium.material ? medium.material->albedo->upper : Vec3{1, 1, 1};
        if (!((extinction.x > 0.f && albedo.x > 0.f) || (extinction.y > 0.f && albedo.y > 0.f) ||
              (extinction.z > 0.f && albedo.z > 0.f)))
            continue;
        const auto bounds = volume_local_bounds(region, medium);
        std::array<double, 16> frame{};
        const auto density_frame = medium.kind == MediumKind::Grid ? medium.grid->index_to_object : Mat4{};
        for (unsigned r = 0; r < 4; ++r)
            for (unsigned c = 0; c < 4; ++c)
                for (unsigned k = 0; k < 4; ++k)
                    frame[r * 4 + c] += double(region.object_to_world(r, k)) * density_frame(k, c);
        for (unsigned corner = 0; corner < 8; ++corner) {
            const auto p = volume_corner(bounds, corner);
            for (unsigned r = 0; r < 3; ++r) {
                const double value =
                    frame[r * 4] * p.x + frame[r * 4 + 1] * p.y + frame[r * 4 + 2] * p.z + frame[r * 4 + 3];
                if (!std::isfinite(value)) return std::nullopt;
                low[r] = std::min(low[r], value);
                high[r] = std::max(high[r], value);
            }
        }
        found = true;
    }
    if (!found) return std::nullopt;
    VolumeBounds result;
    float *lower[]{&result.min.x, &result.min.y, &result.min.z};
    float *upper[]{&result.max.x, &result.max.y, &result.max.z};
    for (unsigned r = 0; r < 3; ++r) {
        if (!(high[r] > low[r]) || low[r] < -std::numeric_limits<float>::max() ||
            high[r] > std::numeric_limits<float>::max())
            return std::nullopt;
        *lower[r] = std::nextafter(float(low[r]), -INFINITY);
        *upper[r] = std::nextafter(float(high[r]), INFINITY);
        const double extent = double(*upper[r]) - *lower[r];
        if (!std::isfinite(*lower[r]) || !std::isfinite(*upper[r]) || !(extent > 0.) || !std::isfinite(float(extent)) ||
            !std::isfinite(float(1. / extent)))
            return std::nullopt;
    }
    return result;
}
} // namespace sowilo
