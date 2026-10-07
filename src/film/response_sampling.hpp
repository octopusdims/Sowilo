#pragma once

#include "film/response.hpp"
#include "core/dsl_math.hpp"

namespace sowilo::gpu {
inline Float3 film_matrix(const std::array<float, 9> &m, V3 v) {
    const auto x = extract<0>(v), y = extract<1>(v), z = extract<2>(v);
    return make_float3(m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z);
}
// Per-path sensor response, before accumulation. Defaults preserve raw RGB exactly.
inline Float3 film_response(const FilmResponse &response, V3 radiance) {
    Var<runes::float3> value = radiance;
    if (response.scale != 1.f) value.store(scale(value.load(), response.scale));
    if (std::isfinite(response.max_component)) {
        const auto xyz = film_matrix(xyz_from_rgb, value.load());
        const auto maximum = maximum_component(xyz);
        if_(maximum > response.max_component,
            [&] { value.store(scale(value.load(), response.max_component / maximum)); });
    }
    if (response.white_balance) value.store(film_matrix(*response.white_balance, value.load()));
    return value.load();
}
} // namespace sowilo::gpu
