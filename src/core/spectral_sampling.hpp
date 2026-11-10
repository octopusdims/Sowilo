#pragma once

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

[[nodiscard]] inline Wavelength sample_wavelength(F u) {
    return {Float{spectral_lambda_min_nm + spectral_lambda_span_nm * u}};
}

[[nodiscard]] inline Float4 spectral_observer(const SpectralResources &resources, Wavelength wavelength) {
    const auto p =
        clamp((wavelength.nm - spectral_lambda_min_nm) / spectral_cie_step_nm, 0.f, static_cast<float>(cie.size() - 1));
    const auto lower = cast<std::uint32_t>(minimum(p, static_cast<float>(cie.size() - 2)));
    const auto a = resources.observer->read(lower), b = resources.observer->read(lower + 1u);
    return a + scale(b - a, p - cast<float>(lower));
}

[[nodiscard]] inline Float evaluate_spectral_curve(const runes::ImmutableBuffer<runes::float2> &knots, U offset,
                                                   U count, Wavelength wavelength) {
    Var<float> result = 0.f;
    if (knots.empty()) return result.load();
    if_(count >= 2u, [&] {
        const auto last = offset + (count - 1u);
        const auto first_nm = extract<0>(knots->read(offset)), last_nm = extract<0>(knots->read(last));
        if_((wavelength.nm >= first_nm) & (wavelength.nm <= last_nm), [&] {
            Var<std::uint32_t> lo = offset, hi = last;
            while_([&] { return hi.load() - lo.load() > 1u; },
                   [&] {
                       const auto mid = lo.load() + (hi.load() - lo.load()) / 2u;
                       if_else(
                           wavelength.nm < extract<0>(knots->read(mid)), [&] { hi.store(mid); },
                           [&] { lo.store(mid); });
                   });
            const auto a = knots->read(lo.load()), b = knots->read(hi.load());
            const auto t = (wavelength.nm - extract<0>(a)) / (extract<0>(b) - extract<0>(a));
            const auto v0 = extract<1>(a), v1 = extract<1>(b);
            // Preserve the host knot bounds after FP32 rounding.
            result.store(clamp((1.f - t) * v0 + t * v1, minimum(v0, v1), maximum(v0, v1)));
        });
    });
    return result.load();
}

namespace spectral_detail {
// Jakob/Hanika bounded sigmoid fit to linear sRGB in D65, as in PBRT's RGB2Spec lookup.
[[nodiscard]] inline Float fit(const SpectralResources &resources, V3 rgb, Wavelength wavelength) {
    const auto r = extract<0>(rgb), g = extract<1>(rgb), b = extract<2>(rgb);
    Var<float> result = r;
    if_((r != g) | (r != b), [&] {
        Var<std::uint32_t> sector = 2u;
        Var<float> x = r, y = g, z = b;
        if_else((r > g) & (r > b),
                [&] {
                    sector.store(0u);
                    x.store(g);
                    y.store(b);
                    z.store(r);
                },
                [&] {
                    if_((g >= r) & (g > b), [&] {
                        sector.store(1u);
                        x.store(b);
                        y.store(r);
                        z.store(g);
                    });
                });
        constexpr auto resolution = spectral_rgb_table_resolution;
        const auto sx = (x.load() / z.load()) * float(resolution - 1u);
        const auto sy = (y.load() / z.load()) * float(resolution - 1u);
        const auto ix = cast<std::uint32_t>(minimum(sx, float(resolution - 2u)));
        const auto iy = cast<std::uint32_t>(minimum(sy, float(resolution - 2u)));
        const auto dx = sx - cast<float>(ix), dy = sy - cast<float>(iy);
        Var<std::uint32_t> lo = 0u, hi = resolution - 1u;
        while_([&] { return hi.load() - lo.load() > 1u; },
               [&] {
                   const auto mid = (lo.load() + hi.load()) / 2u;
                   if_else(resources.rgb_scale->read(mid) < z.load(), [&] { lo.store(mid); }, [&] { hi.store(mid); });
               });
        const auto z0 = resources.rgb_scale->read(lo.load()), z1 = resources.rgb_scale->read(hi.load());
        const auto dz = (z.load() - z0) / (z1 - z0);
        const auto base = ((sector.load() * resolution + lo.load()) * resolution + iy) * resolution + ix;
        const auto lerp = [](V3 a, V3 b, F t) { return a + scale(b - a, t); };
        const auto row = [&](U start) {
            return lerp(resources.rgb_coefficients->read(start), resources.rgb_coefficients->read(start + 1u), dx);
        };
        const auto plane = [&](U start) { return lerp(row(start), row(start + resolution), dy); };
        const auto c = lerp(plane(base), plane(base + resolution * resolution), dz);
        const auto p = (wavelength.nm - spectral_lambda_min_nm) / spectral_lambda_span_nm;
        const auto q = (extract<0>(c) * p + extract<1>(c)) * p + extract<2>(c);
        const auto root = sqrt(1.f + q * q);
        // Rationalize the negative tail to avoid subtracting two values near .5.
        if_else(
            q < 0.f, [&] { result.store(.5f / (root * (root - q))); },
            [&] { result.store(clamp(.5f + .5f * q / root, 0.f, 1.f)); });
    });
    return result.load();
}
} // namespace spectral_detail

[[nodiscard]] inline Float reflectance(const SpectralResources &resources, V3 rgb, Wavelength wavelength) {
    return spectral_detail::fit(resources, clamp(rgb, runes::float3{0.f, 0.f, 0.f}, runes::float3{1.f, 1.f, 1.f}),
                                wavelength);
}

// Legacy optical coefficients are values at 450, 550 and 650 nm, not RGB colors.
[[nodiscard]] inline Float coefficient(const SpectralResources &, V3 rgb, Wavelength wavelength) {
    const auto r = extract<0>(rgb), g = extract<1>(rgb), b = extract<2>(rgb);
    const auto interpolate = [](F a, F b, F t) { return clamp((1.f - t) * a + t * b, minimum(a, b), maximum(a, b)); };
    Var<float> result = g;
    if_else(
        wavelength.nm < 550.f,
        [&] { result.store(interpolate(b, g, clamp((wavelength.nm - 450.f) / 100.f, 0.f, 1.f))); },
        [&] { result.store(interpolate(g, r, clamp((wavelength.nm - 550.f) / 100.f, 0.f, 1.f))); });
    return result.load();
}

[[nodiscard]] inline Float reconstruct_illuminant(const SpectralResources &resources, V3 rgb, Wavelength wavelength) {
    const auto maximum = maximum_component(rgb);
    Var<float> result = 0.f;
    if_(maximum > 0.f, [&] {
        // Normalize first to avoid overflow in 2*maximum and division by tiny scalars.
        const auto normalized =
            make_float3(extract<0>(rgb) / maximum, extract<1>(rgb) / maximum, extract<2>(rgb) / maximum);
        const auto fit = spectral_detail::fit(resources, scale(normalized, .5f), wavelength);
        result.store(maximum * (2.f * fit * extract<3>(spectral_observer(resources, wavelength))));
    });
    return result.load();
}

} // namespace sowilo::dsl
