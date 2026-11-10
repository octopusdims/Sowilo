#pragma once

#include "film/response.hpp"
#include "core/dsl_math.hpp"
#include "core/spectral_sampling.hpp"

namespace sowilo::dsl {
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

// The uniform wavelength PDF is applied once to the completed spectral path.
inline Float3 spectral_film_response(const FilmResponse &response, const SpectralResources &resources,
                                     Wavelength wavelength, F radiance) {
    constexpr auto projection_weight = static_cast<float>(spectral_lambda_span_nm / spectral_cie_y_integral);
    const auto observer = xyz(spectral_observer(resources, wavelength));
    Var<runes::float3> sensor = scale(scale(observer, projection_weight), radiance);
    if (response.scale != 1.f) sensor.store(scale(sensor.load(), response.scale));
    if (std::isfinite(response.max_component)) {
        const auto maximum = maximum_component(sensor.load());
        if_(maximum > response.max_component,
            [&] { sensor.store(scale(sensor.load(), response.max_component / maximum)); });
    }
    constexpr auto matrix = [] {
        std::array<float, 9> result{};
        for (std::size_t i = 0; i < result.size(); ++i) result[i] = static_cast<float>(rgb_from_xyz[i]);
        return result;
    }();
    const auto rgb = film_matrix(matrix, sensor.load());
    return response.white_balance ? film_matrix(*response.white_balance, rgb) : rgb;
}
} // namespace sowilo::dsl
