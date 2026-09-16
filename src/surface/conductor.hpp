#pragma once

#include "surface/fresnel.hpp"

namespace sowilo::gpu {

inline Evaluation evaluate_conductor(const BsdfParameters &, const Surface &, V3,
                                     TransportMode = TransportMode::Radiance) {
    return {Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
}

inline Scatter sample_conductor(const BsdfParameters &m, const Surface &surface, F, F, F,
                                TransportMode = TransportMode::Radiance) {
    auto result = null_scatter();
    Float3 n = surface.ns;
    if_(dot3(n, surface.wo) < 0.f, [&] { n = -n; });
    auto cos_i = clamp(dot3(surface.wo, n), 0.f, 1.f);
    if_(cos_i > 0.f, [&] {
        auto wi = normalized(scale(n, 2.f * cos_i) - surface.wo);
        if_(reflection_hemisphere(surface, wi), [&] {
            result = discrete_scatter(wi, conductor_fresnel(cos_i, m.color, m.absorption), Float{1.f},
                ScatterFlags::Reflection);
        });
    });
    return result;
}

} // namespace sowilo::gpu
