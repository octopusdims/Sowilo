#pragma once
#include "core/shader.hpp"

#include "core/dsl_math.hpp"
#include <limits>

namespace sowilo::dsl {

inline Float ggx_D(Float3 wm, Float alpha, Float alpha_y) {
    auto sx = wm.x / alpha;
    auto sy = wm.y / alpha_y;
    auto z = wm.z;
    auto d = sx * sx + sy * sy + z * z;
    Var result = 0.f;
    $if (z > 0.f) {
        result = 1.f / (pi * alpha * alpha_y * d * d);
    };
    return result;
}

inline Float ggx_lambda(Float3 w, Float alpha, Float alpha_y) {
    auto z = abs_preserve_negative_zero(w.z);
    Var result = std::numeric_limits<float>::infinity();
    $if (z > 1e-8f) {
        auto x = alpha * w.x, y = alpha_y * w.y;
        result = (sqrt(1.f + (x * x + y * y) / (z * z)) - 1.f) * .5f;
    };
    return result;
}

inline Float3 ggx_visible_normal(Float3 wo, Float alpha, Float alpha_y, Float u, Float v) {
    auto vh = normalize_safe(make_float3(alpha * wo.x, alpha_y * wo.y, wo.z), 1e-30f);
    Var t1 = runes::float3{1, 0, 0};
    $if (vh.z < .99999f) {
        t1 = normalize_safe(cross(Float3{runes::float3{0, 0, 1}}, vh), 1e-30f);
    };
    auto t2 = cross(vh, t1);
    auto radius = sqrt(u);
    auto phi = v * (2.f * pi);
    auto px = radius * cos(phi);
    Var py = radius * sin(phi);
    auto blend = (1.f + vh.z) * .5f;
    py = (1.f - blend) * sqrt(max(1.f - px * px, 0.f)) + blend * py;
    auto pz = sqrt(max(1.f - px * px - py * py, 0.f));
    auto nh = t1 * px + t2 * py + vh * pz;
    return normalize_safe(make_float3(alpha * nh.x, alpha_y * nh.y, max(nh.z, 1e-6f)), 1e-30f);
}
inline Float ggx_D(Float3 wm, Float alpha) { return ggx_D(wm, alpha, alpha); }
inline Float ggx_lambda(Float3 w, Float alpha) { return ggx_lambda(w, alpha, alpha); }
inline Float3 ggx_visible_normal(Float3 wo, Float alpha, Float u, Float v) {
    return ggx_visible_normal(wo, alpha, alpha, u, v);
}

} // namespace sowilo::dsl
