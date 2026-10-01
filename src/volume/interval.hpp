#pragma once
#include "volume/control_polynomial.hpp"

namespace sowilo::gpu::volume {
struct Interval {
    Float end;
    // Physical extinction and source/collision proposal rates are distinct.
    Float extinction_majorant = 0.f, candidate_rate = 0.f;
    Float3 heterogeneous_extinction_bound = runes::float3{};
    Float3 heterogeneous_extinction_minimum = runes::float3{}, heterogeneous_extinction_average = runes::float3{};
    Float3 heterogeneous_extinction_control = runes::float3{};
    ControlPolynomial polynomial;
    Float3 residual_minimum = runes::float3{}, residual_maximum = runes::float3{};
    // Conservative proposal support, never a substitute for physical values.
    Float3 scattering_average = runes::float3{};
    Float grid_source_bound = 0.f;
    Float3 homogeneous_extinction = runes::float3{}, homogeneous_scattering = runes::float3{};
    Float3 homogeneous_emission = runes::float3{};
    Bool heterogeneous = false;
    Bool scattering_varying = false, emission_varying = false;
};
} // namespace sowilo::gpu::volume
