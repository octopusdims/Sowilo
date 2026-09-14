#pragma once

#include "core/math.hpp"

#include <string>

namespace sowilo {

struct Checker {
    std::string name;
    Vec3 even{};
    Vec3 odd{};
    Vec2 uv_scale{1.f, 1.f};
    Vec2 uv_offset{};
};

} // namespace sowilo
