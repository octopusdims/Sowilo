#pragma once

#include "core/dsl_math.hpp"

namespace sowilo::dsl {

inline Float square_wave_integral(F x) {
    auto periods = floor(x * .5f);
    return periods + clamp(x - periods * 2.f - 1.f, 0.f, 1.f);
}
inline Float odd_fraction(F center, F width) {
    Var<float> value = 0.f;
    if_else(
        width > 1e-7f,
        [&] {
            auto half_width = width * .5f;
            value.store(
                clamp((square_wave_integral(center + half_width) - square_wave_integral(center - half_width)) / width,
                      0.f, 1.f));
        },
        [&] {
            // Floating-point parity also works for negative UVs and avoids a
            // float-to-int overflow for large, still representable coordinates.
            auto cell = floor(center);
            value.store(cell - 2.f * floor(cell * .5f));
        });
    return value.load();
}

// UVs and full box widths are in checker-cell coordinates, after uv_scale and
// uv_offset. A zero width requests point sampling along that axis.
inline Float3 checker(V2 uv, F width_u, F width_v, V3 even, V3 odd) {
    auto px = odd_fraction(extract<0>(uv), width_u);
    auto py = odd_fraction(extract<1>(uv), width_v);
    auto weight = clamp((1.f - (1.f - 2.f * px) * (1.f - 2.f * py)) * .5f, 0.f, 1.f);
    return scale(even, 1.f - weight) + scale(odd, weight);
}

} // namespace sowilo::dsl
