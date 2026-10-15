#pragma once
#include "medium/density_grid.hpp"
#include "scene/placed_volume.hpp"
#include <algorithm>

namespace sowilo {

inline float maximum_extinction(const Medium &medium) {
    const auto extinction =
        medium.material ? material_extinction_upper(*medium.material) : medium.sigma_a + medium.sigma_s;
    return std::max({extinction.x, extinction.y, extinction.z});
}

// These queries do not validate the medium. Callers retain their own error
// policy and validation order; in particular upload rejects missing grid assets.
inline bool medium_absorbs(const Medium &medium) {
    if (!medium.material) return std::max({medium.sigma_a.x, medium.sigma_a.y, medium.sigma_a.z}) > 0.f;
    if (!medium.material->albedo) return false;
    const auto extinction = material_extinction_upper(*medium.material);
    const auto albedo = medium.material->albedo->lower;
    // Test factors before multiplying: per-unit absorption can underflow even
    // when scaling extinction by density first yields nonzero absorption.
    return (extinction.x > 0.f && albedo.x < 1.f) || (extinction.y > 0.f && albedo.y < 1.f) ||
           (extinction.z > 0.f && albedo.z < 1.f);
}

inline bool has_volume_density(const Medium &medium) {
    return medium.kind != MediumKind::Grid || (medium.grid && !medium.grid->empty() && medium.density_scale != 0.f);
}

// The grid asset must be present when querying a grid region's support.
inline VolumeBounds volume_local_bounds(const Volume &region, const Medium &medium) {
    return medium.kind == MediumKind::Grid ? medium.grid->bounds() : region.bounds;
}

} // namespace sowilo
