#pragma once

#include "surface/scattering.hpp"

namespace sowilo::dsl {

inline Float dielectric_fresnel(F cosine, F eta) {
    auto c = clamp(cosine, 0.f, 1.f);
    auto sin2_t = maximum(1.f - c * c, 0.f) / (eta * eta);
    Var<float> result = 1.f;
    if_(sin2_t < 1.f, [&] {
        auto ct = sqrt(maximum(1.f - sin2_t, 0.f));
        auto parallel = (eta * c - ct) / maximum(eta * c + ct, 1e-20f);
        auto perpendicular = (c - eta * ct) / maximum(c + eta * ct, 1e-20f);
        result.store((parallel * parallel + perpendicular * perpendicular) * .5f);
    });
    return result.load();
}

// Diffuse Fresnel approximation for a dielectric coating. The branch for
// eta<1 remains meaningful for explicitly authored coating indices below 1.
inline Float diffuse_fresnel(F eta) {
    Var<float> result = 0.f;
    if_else(
        eta < 1.f, [&] { result.store(-.4399f + .7099f / eta - .3319f / (eta * eta) + .0636f / (eta * eta * eta)); },
        [&] { result.store(-1.4399f / (eta * eta) + .7099f / eta + .6681f + .0636f * eta); });
    return clamp(result.load(), 0.f, .999f);
}

inline Float conductor_fresnel_channel(F cosine, F eta, F k) {
    auto c = clamp(cosine, 0.f, 1.f);
    auto c2 = c * c;
    auto s2 = maximum(1.f - c2, 0.f);
    auto eta2 = eta * eta;
    auto k2 = k * k;
    auto t0 = eta2 - k2 - s2;
    auto a2b2 = sqrt(maximum(t0 * t0 + 4.f * eta2 * k2, 0.f));
    auto a = sqrt(maximum(.5f * (a2b2 + t0), 0.f));
    auto t1 = a2b2 + c2;
    auto t2 = 2.f * c * a;
    auto rs = (t1 - t2) / maximum(t1 + t2, 1e-20f);
    auto t3 = c2 * a2b2 + s2 * s2;
    auto t4 = t2 * s2;
    auto rp = rs * (t3 - t4) / maximum(t3 + t4, 1e-20f);
    return clamp(.5f * (rs + rp), 0.f, 1.f);
}

inline Float3 conductor_fresnel(F cosine, V3 eta, V3 k) {
    return make_float3(conductor_fresnel_channel(cosine, extract<0>(eta), extract<0>(k)),
                       conductor_fresnel_channel(cosine, extract<1>(eta), extract<1>(k)),
                       conductor_fresnel_channel(cosine, extract<2>(eta), extract<2>(k)));
}

} // namespace sowilo::dsl
