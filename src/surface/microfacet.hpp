#pragma once

#include "core/dsl_math.hpp"
#include <limits>

namespace sowilo::dsl {

inline Float ggx_D(V3 wm, F alpha, F alpha_y) {
    auto sx = wm.x / alpha;
    auto sy = wm.y / alpha_y;
    auto z = wm.z;
    auto d = sx * sx + sy * sy + z * z;
    Var<float> result = 0.f;
    if_(z > 0.f, [&] { result.store(1.f / (pi * alpha * alpha_y * d * d)); });
    return result.load();
}

inline Float ggx_lambda(V3 w, F alpha, F alpha_y) {
    auto z = absolute(w.z);
    Var<float> result = std::numeric_limits<float>::infinity();
    if_(z > 1e-8f, [&] {
        auto x = alpha * w.x, y = alpha_y * w.y;
        result.store((sqrt(1.f + (x * x + y * y) / (z * z)) - 1.f) * .5f);
    });
    return result.load();
}

inline Float3 ggx_visible_normal(V3 wo, F alpha, F alpha_y, F u, F v) {
    auto vh = normalized(make_float3(alpha * wo.x, alpha_y * wo.y, wo.z));
    Var<runes::float3> t1 = runes::float3{1, 0, 0};
    if_(vh.z < .99999f, [&] { t1.store(normalized(cross3(Float3{runes::float3{0, 0, 1}}, vh))); });
    auto t2 = cross3(vh, t1.load());
    auto radius = sqrt(u);
    auto phi = v * (2.f * pi);
    auto px = radius * cos(phi);
    Var<float> py = radius * sin(phi);
    auto blend = (1.f + vh.z) * .5f;
    py.store((1.f - blend) * sqrt(maximum(1.f - px * px, 0.f)) + blend * py.load());
    auto pz = sqrt(maximum(1.f - px * px - py.load() * py.load(), 0.f));
    auto nh = scale(t1.load(), px) + scale(t2, py.load()) + scale(vh, pz);
    return normalized(make_float3(alpha * nh.x, alpha_y * nh.y, maximum(nh.z, 1e-6f)));
}
inline Float ggx_D(V3 wm, F alpha) { return ggx_D(wm, alpha, alpha); }
inline Float ggx_lambda(V3 w, F alpha) { return ggx_lambda(w, alpha, alpha); }
inline Float3 ggx_visible_normal(V3 wo, F alpha, F u, F v) { return ggx_visible_normal(wo, alpha, alpha, u, v); }

} // namespace sowilo::dsl
