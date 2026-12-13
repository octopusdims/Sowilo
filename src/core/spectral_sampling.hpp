#pragma once
#include "core/shader.hpp"

#include "core/dsl_math.hpp"
#include "core/spectral_curve.hpp"
#include "core/spectral_resources.hpp"

namespace sowilo::dsl {

struct Wavelength {
    Float nm;
};

struct SpectralContext {
    const sowilo::SpectralResources &resources;
    Wavelength wavelength;
};

[[nodiscard]] inline Wavelength sample_wavelength(Float u) {
    return {Float{spectral_lambda_min_nm + spectral_lambda_span_nm * u}};
}

[[nodiscard]] inline Float4 spectral_observer(const SpectralResources &resources, Wavelength wavelength) {
    const auto p =
        clamp((wavelength.nm - spectral_lambda_min_nm) / spectral_cie_step_nm, 0.f, static_cast<float>(cie.size() - 1));
    const auto lower = cast<std::uint32_t>(minimum(p, static_cast<float>(cie.size() - 2)));
    const auto a = resources.observer->read(lower), b = resources.observer->read(lower + 1u);
    return a + (b - a) * (p - cast<float>(lower));
}

[[nodiscard]] inline Float evaluate_spectral_curve(const runes::ImmutableBuffer<runes::float2> &knots, UInt offset,
                                                   UInt count, Wavelength wavelength) {
    Var result = 0.f;
    if (knots.empty()) return result;
    $if (count >= 2u) {
        const auto last = offset + (count - 1u);
        const auto first_nm = knots->read(offset).x, last_nm = knots->read(last).x;
        $if (all(wavelength.nm >= first_nm, wavelength.nm <= last_nm)) {
            Var lo = offset, hi = last;
            $while (hi - lo > 1u) {
                const auto mid = lo + (hi - lo) / 2u;
                $if (wavelength.nm < knots->read(mid).x) {
                    hi = mid;
                } $else {
                    lo = mid;
                };
            };
            const auto a = knots->read(lo), b = knots->read(hi);
            const auto t = (wavelength.nm - a.x) / (b.x - a.x);
            const auto v0 = a.y, v1 = b.y;
            // Preserve the host knot bounds after FP32 rounding.
            result = clamp((1.f - t) * v0 + t * v1, minimum(v0, v1), maximum(v0, v1));
        };
    };
    return result;
}

namespace spectral_detail {
// Jakob/Hanika bounded sigmoid fit to linear sRGB in D65, as in PBRT's RGB2Spec lookup.
[[nodiscard]] inline Float fit(const SpectralResources &resources, Float3 rgb, Wavelength wavelength) {
    const auto r = rgb.x, g = rgb.y, b = rgb.z;
    Var result = r;
    $if (any(r != g, r != b)) {
        Var sector = 2u;
        Var x = r, y = g, z = b;
        $if (all(r > g, r > b)) {
            sector = 0u;
            x = g;
            y = b;
            z = r;
        } $else {
            $if (all(g >= r, g > b)) {
                sector = 1u;
                x = b;
                y = r;
                z = g;
            };
        };
        constexpr auto resolution = spectral_rgb_table_resolution;
        const auto sx = (x / z) * float(resolution - 1u);
        const auto sy = (y / z) * float(resolution - 1u);
        const auto ix = cast<std::uint32_t>(minimum(sx, float(resolution - 2u)));
        const auto iy = cast<std::uint32_t>(minimum(sy, float(resolution - 2u)));
        const auto dx = sx - cast<float>(ix), dy = sy - cast<float>(iy);
        Var lo = 0u, hi = resolution - 1u;
        $while (hi - lo > 1u) {
            const auto mid = (lo + hi) / 2u;
            $if (resources.rgb_scale->read(mid) < z) {
                lo = mid;
            } $else {
                hi = mid;
            };
        };
        const auto z0 = resources.rgb_scale->read(lo), z1 = resources.rgb_scale->read(hi);
        const auto dz = (z - z0) / (z1 - z0);
        const auto base = ((sector * resolution + lo) * resolution + iy) * resolution + ix;
        const auto lerp = [](Float3 a, Float3 b, Float t) { return a + (b - a) * t; };
        const auto row = [&](UInt start) {
            return lerp(resources.rgb_coefficients->read(start), resources.rgb_coefficients->read(start + 1u), dx);
        };
        const auto plane = [&](UInt start) { return lerp(row(start), row(start + resolution), dy); };
        const auto c = lerp(plane(base), plane(base + resolution * resolution), dz);
        const auto p = (wavelength.nm - spectral_lambda_min_nm) / spectral_lambda_span_nm;
        const auto q = (c.x * p + c.y) * p + c.z;
        const auto root = sqrt(1.f + q * q);
        // Rationalize the negative tail to avoid subtracting two values near .5.
        $if (q < 0.f) {
            result = .5f / (root * (root - q));
        } $else {
            result = clamp(.5f + .5f * q / root, 0.f, 1.f);
        };
    };
    return result;
}
} // namespace spectral_detail

[[nodiscard]] inline Float reflectance(const SpectralResources &resources, Float3 rgb, Wavelength wavelength) {
    return spectral_detail::fit(resources, clamp(rgb, runes::float3{0.f, 0.f, 0.f}, runes::float3{1.f, 1.f, 1.f}),
                                wavelength);
}

// Legacy optical coefficients are values at 450, 550 and 650 nm, not RGB colors.
[[nodiscard]] inline Float coefficient(const SpectralResources &, Float3 rgb, Wavelength wavelength) {
    const auto r = rgb.x, g = rgb.y, b = rgb.z;
    const auto interpolate = [](Float a, Float b, Float t) {
        return clamp((1.f - t) * a + t * b, minimum(a, b), maximum(a, b));
    };
    Var result = g;
    $if (wavelength.nm < 550.f) {
        result = interpolate(b, g, clamp((wavelength.nm - 450.f) / 100.f, 0.f, 1.f));
    } $else {
        result = interpolate(g, r, clamp((wavelength.nm - 550.f) / 100.f, 0.f, 1.f));
    };
    return result;
}

[[nodiscard]] inline Float reconstruct_illuminant(const SpectralResources &resources, Float3 rgb,
                                                  Wavelength wavelength) {
    const auto maximum = maximum_component(rgb);
    Var result = 0.f;
    $if (maximum > 0.f) {
        // Normalize first to avoid overflow in 2*maximum and division by tiny scalars.
        const auto normalized = make_float3(rgb.x / maximum, rgb.y / maximum, rgb.z / maximum);
        const auto fit = spectral_detail::fit(resources, normalized * .5f, wavelength);
        result = maximum * (2.f * fit * spectral_observer(resources, wavelength).w);
    };
    return result;
}

} // namespace sowilo::dsl
