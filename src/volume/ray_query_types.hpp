#pragma once
#include "core/dsl_math.hpp"

namespace sowilo::gpu::volume {
struct Coefficients {
    Float3 extinction = runes::float3{}, scattering = runes::float3{};
    Float3 absorption = runes::float3{}, emission = runes::float3{};
};
// Preserve the original ray parameterization for thin volumes at large offsets.
struct RayPoint {
    Float3 origin, direction;
    Float distance, limit;
};
struct ScatteringSupport {
    Bool valid = false;
    Float begin = 0.f, end = 0.f;
};
} // namespace sowilo::gpu::volume
