#pragma once
#include "core/dsl_math.hpp"

namespace sowilo::gpu::volume {
// Physical extinction bounds. Proposal rates and residual control stay with transport.
struct GridExtinctionBounds {
    Var<runes::float3> heterogeneous_extinction_bound = runes::float3{};
    Var<runes::float3> heterogeneous_extinction_minimum = runes::float3{},
                       heterogeneous_extinction_average = runes::float3{};
};
struct HomogeneousExtinction {
    Var<runes::float3> homogeneous_extinction = runes::float3{};
};
} // namespace sowilo::gpu::volume
