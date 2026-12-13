#pragma once

#include "core/dsl_math.hpp"

namespace sowilo::dsl {

inline Float offset_component(F point, F normal, F distance) {
    Var<float> result = point + normal * distance;
    if_(normal > 0.f, [&] { result.store(next_float_up(result.load())); });
    if_(normal < 0.f, [&] { result.store(next_float_down(result.load())); });
    return result.load();
}
inline Float3 offset_ray_origin(V3 point, V3 ng, V3 outgoing, V3 position_error) {
    Var<runes::float3> normal = ng;
    if_(dot3(normal.load(), outgoing) < 0.f, [&] { normal.store(-normal.load()); });
    const auto abs_normal = make_float3(absolute(normal.load().x), absolute(normal.load().y),
                                        absolute(normal.load().z));
    // Project the complete position uncertainty onto the geometric normal.
    // Adjacent representable values account for rounding the final offset.
    const auto distance = dot3(position_error, abs_normal);
    return make_float3(offset_component(point.x, normal.load().x, distance),
                       offset_component(point.y, normal.load().y, distance),
                       offset_component(point.z, normal.load().z, distance));
}

} // namespace sowilo::dsl
