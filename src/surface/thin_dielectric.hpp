#pragma once
#include "surface/fresnel.hpp"

namespace sowilo::gpu {
// Sum the infinite internal-reflection series for a lossless parallel sheet.
// Both sides border the same medium: transmission is straight, with eta=1.
inline Float thin_dielectric_reflectance(F cosine, F eta) {
    Float r = 0.f;
    if_(eta != 1.f, [&] { r = dielectric_fresnel(cosine, eta); });
    return 2.f * r / (1.f + r);
}
inline Scatter sample_thin_dielectric(const BsdfParameters &m, const Surface &surface, F component) {
    auto result = null_scatter();
    const auto frame = shading_frame(surface);
    const auto cosine = clamp(dot3(surface.wo, frame.normal), 0.f, 1.f);
    const auto r = thin_dielectric_reflectance(cosine, m.eta);
    if_else(
        component < r,
        [&] {
            const auto wi = normalized(scale(frame.normal, 2.f * cosine) - surface.wo);
            if_(reflection_hemisphere(surface, wi),
                [&] { result = discrete_scatter(wi, splat(r), r, ScatterFlags::Reflection); });
        },
        [&] {
            if_(transmission_hemisphere(surface, -surface.wo),
                [&] { result = discrete_scatter(-surface.wo, splat(1.f - r), 1.f - r, ScatterFlags::Transmission); });
        });
    return result;
}
} // namespace sowilo::gpu
