#pragma once

#include "core/math.hpp"

namespace sowilo {

struct Camera {
    Vec3 position{}, target{}, up{0.f, 1.f, 0.f};
    float fov_degrees{45.f};
};

} // namespace sowilo
