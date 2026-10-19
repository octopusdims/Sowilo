#pragma once
#include "core/math.hpp"

namespace sowilo {

struct VolumeBounds {
    Vec3 min{}, max{};
};

inline Vec3 volume_corner(const VolumeBounds &bounds, unsigned corner) {
    return {(corner & 4) ? bounds.max[0] : bounds.min[0], (corner & 2) ? bounds.max[1] : bounds.min[1],
            (corner & 1) ? bounds.max[2] : bounds.min[2]};
}

} // namespace sowilo
