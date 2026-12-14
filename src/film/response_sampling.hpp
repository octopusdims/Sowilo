#pragma once
#include "core/shader.hpp"

#include "film/response.hpp"
#include "core/dsl_math.hpp"
#include "core/spectral_sampling.hpp"

namespace sowilo::dsl {
inline Float3 film_matrix(const std::array<float, 9> &m, Float3 v) {
    const auto x = v.x, y = v.y, z = v.z;
    return make_float3(m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z);
}
// Per-path sensor response, before accumulation. Defaults preserve raw RGB exactly.
inline Float3 film_response(const FilmResponse &response, Float3 radiance) {
    Var value = radiance;
    if (response.scale != 1.f) value *= response.scale;
    if (std::isfinite(response.max_component)) {
        const auto xyz = film_matrix(xyz_from_rgb, value);
        const auto maximum = maximum_component(xyz);
        $if (maximum > response.max_component) {
            value *= (response.max_component / maximum);
        };
    }
    if (response.white_balance) value = film_matrix(*response.white_balance, value);
    return value;
}

// The uniform wavelength PDF is applied once to the completed spectral path.
inline Float3 spectral_film_response(const FilmResponse &response, const SpectralResources &resources,
                                     Wavelength wavelength, Float radiance) {
    constexpr auto projection_weight = static_cast<float>(spectral_lambda_span_nm / spectral_cie_y_integral);
    const auto observer = spectral_observer(resources, wavelength).xyz();
    Var sensor = observer * projection_weight * radiance;
    if (response.scale != 1.f) sensor *= response.scale;
    if (std::isfinite(response.max_component)) {
        const auto maximum = maximum_component(sensor);
        $if (maximum > response.max_component) {
            sensor *= (response.max_component / maximum);
        };
    }
    constexpr auto matrix = [] {
        std::array<float, 9> result{};
        for (std::size_t i = 0; i < result.size(); ++i) result[i] = static_cast<float>(rgb_from_xyz[i]);
        return result;
    }();
    const auto rgb = film_matrix(matrix, sensor);
    return response.white_balance ? film_matrix(*response.white_balance, rgb) : rgb;
}
} // namespace sowilo::dsl
