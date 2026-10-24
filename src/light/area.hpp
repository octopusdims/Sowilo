#pragma once

#include "surface/emission_resources.hpp"

namespace sowilo {
struct AreaLightResources : SurfaceEmissionResources {
    // Only nonblack emitting triangles have records: {instance, primitive}.
    // An instance's first record is ~0u when it has no selected area lights.
    runes::ImmutableBuffer<runes::uint2> triangles;
    runes::ImmutableBuffer<float> inverse_area;
};
} // namespace sowilo
