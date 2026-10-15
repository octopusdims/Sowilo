#pragma once
#include "core/dsl_math.hpp"

namespace sowilo::gpu::volume {
// Directionless proposal rates. These are not physical extinction.
struct MajorantRates {
    Var<float> extinction_majorant = 0.f, candidate_rate = 0.f;
};
struct ResidualControlValue {
    Var<runes::float3> heterogeneous_extinction_control = runes::float3{};
};
// Conservative proposal support, never a substitute for physical values.
struct ProposalSupport {
    Var<runes::float3> scattering_average = runes::float3{};
    Var<float> grid_source_bound = 0.f;
};
struct HomogeneousProposal {
    Var<runes::float3> homogeneous_scattering = runes::float3{};
    Var<runes::float3> homogeneous_emission = runes::float3{};
};
struct IntervalFlags {
    Var<bool> heterogeneous = false;
    Var<bool> scattering_varying = false, emission_varying = false;
};
} // namespace sowilo::gpu::volume
