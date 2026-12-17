#pragma once
#include "core/shader.hpp"
#include "surface/fresnel.hpp"

namespace sowilo::dsl {
// Sum the infinite internal-reflection series for a lossless parallel sheet.
// Both sides border the same medium: transmission is straight, with eta=1.
inline Float thin_dielectric_reflectance(Float cosine, Float eta) {
    Var r = 0.f;
    $if (eta != 1.f) {
        r = dielectric_fresnel(cosine, eta);
    };
    return 2.f * r / (1.f + r);
}
inline Scatter sample_thin_dielectric(const BsdfParameters &m, const Surface &surface, Float component,
                                      TransportMode mode = TransportMode::Radiance) {
    Var result = null_scatter();
    const auto frame = shading_frame(surface);
    const auto cosine = clamp(dot(surface.wo, frame.normal), 0.f, 1.f);
    const auto r = thin_dielectric_reflectance(cosine, m.eta);
    $if (component < r) {
        const auto wi = normalize_safe(frame.normal * (2.f * cosine) - surface.wo, 1e-30f);
        $if (reflection_hemisphere(surface, wi)) {
            result = specular_scatter(surface, wi, Float3{r}, r, ScatterFlags::Reflection, mode);
        };
    } $else {
        $if (transmission_hemisphere(surface, -surface.wo)) {
            result = discrete_scatter(-surface.wo, Float3{1.f - r}, 1.f - r, ScatterFlags::Transmission);
        };
    };
    return result;
}
} // namespace sowilo::dsl
