#pragma once
#include "core/dsl_math.hpp"

namespace sowilo::gpu::volume {
struct Coefficients {
    Var<runes::float3> extinction = runes::float3{}, scattering = runes::float3{};
    Var<runes::float3> absorption = runes::float3{}, emission = runes::float3{};
};
// Preserve the original ray parameterization for thin volumes at large offsets.
struct RayPoint {
    Float3 origin, direction;
    Float distance, limit;
};
struct ScatteringSupport {
    Var<bool> valid = false;
    Var<float> begin = 0.f, end = 0.f;
};
} // namespace sowilo::gpu::volume
