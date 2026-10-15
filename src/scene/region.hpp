#pragma once
#include "medium/support.hpp"
#include "scene/placed_volume.hpp"
#include <algorithm>

namespace sowilo {

// The grid asset must be present when querying a grid region's support.
inline VolumeBounds volume_local_bounds(const Volume &region, const Medium &medium) {
    return medium.kind == MediumKind::Grid ? medium.grid->bounds() : region.bounds;
}

} // namespace sowilo
