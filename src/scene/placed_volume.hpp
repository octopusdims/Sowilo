#pragma once
#include "medium/medium.hpp"
#include "medium/bounds.hpp"
#include <cstdint>
#include <string>

namespace sowilo {
struct MediumInterface {
    std::uint32_t interior = ~0u, exterior = ~0u; // ~0u denotes vacuum.
};
struct Volume {
    std::string name;
    std::uint32_t medium_index{};
    // Local homogeneous bounds. For a boundary medium, a finite box is only a
    // light-sampling proposal; physical support is determined by mesh crossings.
    VolumeBounds bounds;
    Mat4 object_to_world = runes::identity_matrix<4>();
    bool boundary_medium{}; // Active only while the ray carries medium_index.
};
} // namespace sowilo
