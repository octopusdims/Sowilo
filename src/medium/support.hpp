#pragma once
#include "medium/density_grid.hpp"
#include "medium/medium.hpp"
#include <algorithm>

namespace sowilo {
inline float maximum_extinction(const Medium &medium) {
    const auto extinction =
        medium.material ? material_extinction_upper(*medium.material) : medium.sigma_a + medium.sigma_s;
    return std::max({extinction[0], extinction[1], extinction[2]});
}

// These queries do not validate the medium. Callers retain their own error
// policy and validation order; in particular upload rejects missing grid assets.
inline bool medium_absorbs(const Medium &medium) {
    if (!medium.material) return std::max({medium.sigma_a[0], medium.sigma_a[1], medium.sigma_a[2]}) > 0.f;
    if (!medium.material->albedo) return false;
    const auto extinction = material_extinction_upper(*medium.material);
    const auto albedo = medium.material->albedo->lower;
    // Test factors before multiplying: per-unit absorption can underflow even
    // when scaling extinction by density first yields nonzero absorption.
    return (extinction[0] > 0.f && albedo[0] < 1.f) || (extinction[1] > 0.f && albedo[1] < 1.f) ||
           (extinction[2] > 0.f && albedo[2] < 1.f);
}

inline bool has_volume_density(const Medium &medium) {
    return medium.kind != MediumKind::Grid || (medium.grid && !medium.grid->empty() && medium.density_scale != 0.f);
}

} // namespace sowilo
