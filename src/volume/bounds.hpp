#pragma once
#include "core/math.hpp"

namespace sowilo {

struct VolumeBounds { Vec3 min{}, max{}; };

inline Vec3 volume_corner(const VolumeBounds &bounds, unsigned corner) {
    return {(corner & 4) ? bounds.max.x : bounds.min.x,
            (corner & 2) ? bounds.max.y : bounds.min.y,
            (corner & 1) ? bounds.max.z : bounds.min.z};
}

} // namespace sowilo
