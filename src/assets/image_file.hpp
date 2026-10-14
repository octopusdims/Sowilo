#pragma once
#include "core/math.hpp"
#include <cstdint>
#include <vector>

namespace sowilo {
// Pixels and format metadata from a file. No UV mapping, texture name, or
// reflectance bound. PNG bytes stay packed; color decoding happens on sample.
struct ImageFile {
    std::uint32_t width{}, height{};
    std::vector<Vec3> pixels;
    std::vector<float> alpha;
    std::vector<unsigned char> rgba8;
    bool source_has_alpha{};
};
} // namespace sowilo
