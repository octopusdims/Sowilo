#pragma once
#include "light/environment.hpp"
#include <string>

namespace sowilo {
struct ImageTexture {
    std::string name;
    ImageRgb image;
    Vec2 uv_scale{1, 1};
    Vec2 uv_offset{};
};
} // namespace sowilo
