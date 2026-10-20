#pragma once

#include "surface/emission_resources.hpp"

namespace sowilo {
struct AreaLightResources : SurfaceEmissionResources {
    // Only nonblack emitting triangles have records: {instance, primitive}.
    // An instance's first record is ~0u when it has no selected area lights.
    runes::Buffer<runes::uint2> triangles;
    runes::Buffer<float> inverse_area;
};
} // namespace sowilo
