#pragma once
#include "core/shader.hpp"

#include "core/dsl_math.hpp"

namespace sowilo::dsl {

inline Float square_wave_integral(Float x) {
    auto periods = floor(x * .5f);
    return periods + clamp(x - periods * 2.f - 1.f, 0.f, 1.f);
}
inline Float odd_fraction(Float center, Float width) {
    Var value = 0.f;
    $if (width > 1e-7f) {
        auto half_width = width * .5f;
        value = clamp((square_wave_integral(center + half_width) - square_wave_integral(center - half_width)) / width,
                      0.f, 1.f);
    } $else {
        // Floating-point parity also works for negative UVs and avoids a
        // float-to-int overflow for large, still representable coordinates.
        auto cell = floor(center);
        value = cell - 2.f * floor(cell * .5f);
    };
    return value;
}

// UVs and full box widths are in checker-cell coordinates, after uv_scale and
// uv_offset. A zero width requests point sampling along that axis.
inline Float3 checker(Float2 uv, Float width_u, Float width_v, Float3 even, Float3 odd) {
    auto px = odd_fraction(uv.x, width_u);
    auto py = odd_fraction(uv.y, width_v);
    auto weight = clamp((1.f - (1.f - 2.f * px) * (1.f - 2.f * py)) * .5f, 0.f, 1.f);
    return even * (1.f - weight) + odd * weight;
}

} // namespace sowilo::dsl
