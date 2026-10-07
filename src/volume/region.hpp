#pragma once
#include "volume/density_grid.hpp"
#include "volume/medium.hpp"
#include <algorithm>

namespace sowilo {

inline float maximum_extinction(const Medium &medium) {
    const auto extinction =
        medium.material ? material_extinction_upper(*medium.material) : medium.sigma_a + medium.sigma_s;
    return std::max({extinction.x, extinction.y, extinction.z});
}

// These queries do not validate the medium. Callers retain their own error
// policy and validation order; in particular upload rejects missing grid assets.
inline bool has_volume_density(const Medium &medium) {
    return medium.kind != MediumKind::Grid || (medium.grid && !medium.grid->empty() && medium.density_scale != 0.f);
}

// The grid asset must be present when querying a grid region's support.
inline VolumeBounds volume_local_bounds(const Volume &region, const Medium &medium) {
    return medium.kind == MediumKind::Grid ? medium.grid->bounds() : region.bounds;
}

} // namespace sowilo
