#pragma once
#include "core/shader.hpp"

#include "core/dsl_math.hpp"

namespace sowilo::dsl {

inline Float offset_component(Float point, Float normal, Float distance) {
    Var result = point + normal * distance;
    $if (normal > 0.f) {
        result = next_float_up(result);
    };
    $if (normal < 0.f) {
        result = next_float_down(result);
    };
    return result;
}
inline Float3 offset_ray_origin(Float3 point, Float3 ng, Float3 outgoing, Float3 position_error) {
    Var normal = ng;
    $if (dot(normal, outgoing) < 0.f) {
        normal = -normal;
    };
    const auto abs_normal = make_float3(abs_preserve_negative_zero(normal.x), abs_preserve_negative_zero(normal.y),
                                        abs_preserve_negative_zero(normal.z));
    // Project the complete position uncertainty onto the geometric normal.
    // Adjacent representable values account for rounding the final offset.
    const auto distance = dot(position_error, abs_normal);
    return make_float3(offset_component(point.x, normal.x, distance), offset_component(point.y, normal.y, distance),
                       offset_component(point.z, normal.z, distance));
}

} // namespace sowilo::dsl
