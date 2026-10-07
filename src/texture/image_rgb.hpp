#pragma once

#include "core/math.hpp"

#include <cstdint>
#include <vector>

namespace sowilo {

struct ImageRgb {
    std::uint32_t width{}, height{};
    // Top-to-bottom scanlines, RGB linear radiance. PFM's bottom-to-top rows are flipped on load.
    std::vector<Vec3> pixels;
};

} // namespace sowilo
