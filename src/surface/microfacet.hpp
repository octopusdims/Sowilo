#pragma once

#include "core/dsl_math.hpp"
#include <limits>

namespace sowilo::gpu {

inline Float ggx_D(V3 wm, F alpha) {
    auto sx = extract<0>(wm) / alpha;
    auto sy = extract<1>(wm) / alpha;
    auto z = extract<2>(wm);
    auto d = sx * sx + sy * sy + z * z;
    Float result = 0.f;
    if_(z > 0.f, [&] { result = 1.f / (pi * alpha * alpha * d * d); });
    return result;
}

inline Float ggx_lambda(V3 w, F alpha) {
    auto z = absolute(extract<2>(w));
    Float result = std::numeric_limits<float>::infinity();
    if_(z > 1e-8f, [&] {
        auto xy = extract<0>(w) * extract<0>(w) + extract<1>(w) * extract<1>(w);
        result = (sqrt(1.f + alpha * alpha * xy / (z * z)) - 1.f) * .5f;
    });
    return result;
}

inline Float3 ggx_visible_normal(V3 wo, F alpha, F u, F v) {
    auto vh = normalized(make_float3(alpha * extract<0>(wo), alpha * extract<1>(wo), extract<2>(wo)));
    Float3 t1 = runes::float3{1, 0, 0};
    if_(extract<2>(vh) < .99999f, [&] { t1 = normalized(cross3(Float3{runes::float3{0, 0, 1}}, vh)); });
    auto t2 = cross3(vh, t1);
    auto radius = sqrt(u);
    auto phi = v * (2.f * pi);
    auto px = radius * cos(phi);
    Float py = radius * sin(phi);
    auto blend = (1.f + extract<2>(vh)) * .5f;
    py = (1.f - blend) * sqrt(maximum(1.f - px * px, 0.f)) + blend * py;
    auto pz = sqrt(maximum(1.f - px * px - py * py, 0.f));
    auto nh = scale(t1, px) + scale(t2, py) + scale(vh, pz);
    return normalized(make_float3(alpha * extract<0>(nh), alpha * extract<1>(nh), maximum(extract<2>(nh), 1e-6f)));
}

} // namespace sowilo::gpu
