#pragma once

#include "core/math.hpp"
#include "core/dsl_math.hpp"
#include <algorithm>
#include <numbers>

namespace sowilo {

// Equal-area square map, with +Z at the center and -Z at the corners.
// Each pixel subtends 4*pi/(width*height), independently of its position.
inline Vec3 equal_area_direction(Vec2 p) {
    const auto u = 2.f * p[0] - 1.f, v = 2.f * p[1] - 1.f;
    const auto distance = 1.f - std::abs(u) - std::abs(v), r = 1.f - std::abs(distance);
    const auto phi = (r == 0.f ? 1.f : (std::abs(v) - std::abs(u)) / r + 1.f) * std::numbers::pi_v<float> / 4.f;
    const auto radius = r * std::sqrt(std::max(0.f, 2.f - r * r));
    return {std::copysign(std::cos(phi) * radius, u), std::copysign(std::sin(phi) * radius, v),
            std::copysign(1.f - r * r, distance)};
}
inline Vec2 equal_area_uv(Vec3 d) {
    const auto r = std::sqrt(std::max(0.f, 1.f - std::abs(d[2])));
    const auto phi =
        d[0] == 0.f && d[1] == 0.f
            ? 0.f
            : std::clamp(std::atan2(std::abs(d[1]), std::abs(d[0])) * (2.f / std::numbers::pi_v<float>), 0.f, 1.f);
    float u = r * (1.f - phi), v = r * phi;
    if (d[2] < 0.f) {
        const auto old_u = u;
        u = 1.f - v;
        v = 1.f - old_u;
    }
    return {.5f * (std::copysign(u, d[0]) + 1.f), .5f * (std::copysign(v, d[1]) + 1.f)};
}

// A bilinear tap just outside the square crosses an edge by reflection and
// reverses the other coordinate. Ordinary repeat/clamp creates a sphere seam.
inline std::uint32_t equal_area_texel(int x, int y, std::uint32_t width, std::uint32_t height) {
    const int w = static_cast<int>(width), h = static_cast<int>(height);
    if (x < 0) {
        x = -x - 1;
        y = h - 1 - y;
    }
    if (x >= w) {
        x = 2 * w - 1 - x;
        y = h - 1 - y;
    }
    if (y < 0) {
        y = -y - 1;
        x = w - 1 - x;
    }
    if (y >= h) {
        y = 2 * h - 1 - y;
        x = w - 1 - x;
    }
    return static_cast<std::uint32_t>(y) * width + static_cast<std::uint32_t>(x);
}

namespace dsl {
inline Float signed_magnitude(F magnitude, F sign) {
    Var<float> result = absolute(magnitude);
    if_(sign < 0.f, [&] { result.store(-result.load()); });
    return result.load();
}
inline Float3 equal_area_direction(V2 p) {
    const auto u = 2.f * extract<0>(p) - 1.f, v = 2.f * extract<1>(p) - 1.f;
    const auto distance = 1.f - absolute(u) - absolute(v), r = 1.f - absolute(distance);
    Var<float> phi = pi / 4.f;
    if_(r > 0.f, [&] { phi.store(((absolute(v) - absolute(u)) / r + 1.f) * (pi / 4.f)); });
    const auto radius = r * sqrt(maximum(2.f - r * r, 0.f));
    return make_float3(signed_magnitude(cos(phi.load()) * radius, u), signed_magnitude(sin(phi.load()) * radius, v),
                       signed_magnitude(1.f - r * r, distance));
}
inline Float2 equal_area_uv(V3 d) {
    const auto x = absolute(extract<0>(d)), y = absolute(extract<1>(d)), z = extract<2>(d);
    const auto r = sqrt(maximum(1.f - absolute(z), 0.f));
    Var<float> phi = 0.f;
    if_((x > 0.f) | (y > 0.f), [&] { phi.store(clamp(atan2(y, x) * (2.f / pi), 0.f, 1.f)); });
    Var<float> u = r * (1.f - phi.load()), v = r * phi.load();
    if_(z < 0.f, [&] {
        const auto next_v = 1.f - u.load();
        u.store(1.f - v.load());
        v.store(next_v);
    });
    return make_float2(.5f * (signed_magnitude(u.load(), extract<0>(d)) + 1.f),
                       .5f * (signed_magnitude(v.load(), extract<1>(d)) + 1.f));
}
inline UInt equal_area_texel(Var<std::int32_t> x, Var<std::int32_t> y, std::uint32_t width, std::uint32_t height) {
    const int w = static_cast<int>(width), h = static_cast<int>(height);
    if_(x.load() < 0, [&] {
        x.store(-x.load() - 1);
        y.store(h - 1 - y.load());
    });
    if_(x.load() >= w, [&] {
        x.store(2 * w - 1 - x.load());
        y.store(h - 1 - y.load());
    });
    if_(y.load() < 0, [&] {
        y.store(-y.load() - 1);
        x.store(w - 1 - x.load());
    });
    if_(y.load() >= h, [&] {
        y.store(2 * h - 1 - y.load());
        x.store(w - 1 - x.load());
    });
    return cast<std::uint32_t>(y.load()) * width + cast<std::uint32_t>(x.load());
}
} // namespace sowilo::dsl
} // namespace sowilo
