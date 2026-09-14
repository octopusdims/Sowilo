#pragma once

#include "core/dsl_math.hpp"

namespace sowilo::gpu {

inline Float offset_component(F point, F normal, F distance) {
    Float result = point + normal * distance;
    if_(normal > 0.f, [&] { result = next_float_up(result); });
    if_(normal < 0.f, [&] { result = next_float_down(result); });
    return result;
}
inline Float3 offset_ray_origin(V3 point, V3 ng, V3 outgoing, V3 position_error) {
    Float3 normal = ng;
    if_(dot3(normal, outgoing) < 0.f, [&] { normal = -normal; });
    const auto abs_normal = make_float3(absolute(extract<0>(normal)), absolute(extract<1>(normal)),
                                      absolute(extract<2>(normal)));
    // Project the complete position uncertainty onto the geometric normal.
    // Adjacent representable values account for rounding the final offset.
    const auto distance = dot3(position_error, abs_normal);
    return make_float3(offset_component(extract<0>(point), extract<0>(normal), distance),
        offset_component(extract<1>(point), extract<1>(normal), distance),
        offset_component(extract<2>(point), extract<2>(normal), distance));
}

} // namespace sowilo::gpu
