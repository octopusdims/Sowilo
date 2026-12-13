#pragma once

#include "core/dsl_math.hpp"

namespace sowilo::dsl {

inline Float3 cosine_hemisphere(Float u, Float v) {
    auto r = sqrt(u);
    auto phi = v * (2.f * pi);
    return make_float3(r * cos(phi), r * sin(phi), sqrt(maximum(1.f - u, 0.f)));
}

} // namespace sowilo::dsl
