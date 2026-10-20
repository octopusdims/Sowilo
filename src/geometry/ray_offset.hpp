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
    const auto abs_normal = make_float3(absolute(extract<0>(normal.load())), absolute(extract<1>(normal.load())),
                                        absolute(extract<2>(normal.load())));
    // Project the complete position uncertainty onto the geometric normal.
    // Adjacent representable values account for rounding the final offset.
    const auto distance = dot3(position_error, abs_normal);
    return make_float3(offset_component(extract<0>(point), extract<0>(normal.load()), distance),
                       offset_component(extract<1>(point), extract<1>(normal.load()), distance),
                       offset_component(extract<2>(point), extract<2>(normal.load()), distance));
}

} // namespace sowilo::dsl
