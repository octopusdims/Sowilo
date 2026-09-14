#pragma once

#include "core/dsl_math.hpp"

namespace sowilo::gpu {

inline Float offset_component(F point, F normal, F distance) {
    Float result = point + normal * distance;
    if_(normal > 0.f, [&] { result = next_float_up(result); });
    if_(normal < 0.f, [&] { result = next_float_down(result); });
    return result;
}
inline Float3 offset_ray_origin(V3 point, V3 ng, V3 outgoing) {
    Float3 normal = ng;
    if_(dot3(normal, outgoing) < 0.f, [&] { normal = -normal; });
    const auto magnitude = maximum(maximum(absolute(extract<0>(point)),
        maximum(absolute(extract<1>(point)), absolute(extract<2>(point)))), 1.f);
    // Position-scaled FP32 offset, followed by outward adjacent values.
    const auto distance = magnitude * (32.f * 0x1p-23f);
    return make_float3(offset_component(extract<0>(point), extract<0>(normal), distance),
        offset_component(extract<1>(point), extract<1>(normal), distance),
        offset_component(extract<2>(point), extract<2>(normal), distance));
}

} // namespace sowilo::gpu
