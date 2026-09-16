#pragma once

#include "surface/fresnel.hpp"

namespace sowilo::gpu {

inline Evaluation evaluate_dielectric(const BsdfParameters &, const Surface &, V3,
                                      TransportMode = TransportMode::Radiance) {
    return {Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
}

inline Scatter sample_dielectric(const BsdfParameters &m, const Surface &surface, F component, F, F,
                                 TransportMode mode = TransportMode::Radiance) {
    auto result = null_scatter();
    // The medium belongs to the geometric boundary; smoothing only changes
    // the scattering frame, not which side of that boundary contains glass.
    Float3 n = surface.ns;
    Float eta = m.eta;
    if_(dot3(surface.wo, surface.ng) < 0.f, [&] { eta = 1.f / eta; });
    if_(dot3(surface.wo, n) < 0.f, [&] { n = -n; });
    // An index-matched boundary is an exact straight-through event, including
    // grazing incidence where 1-cos^2 can round to one in FP32.
    if_else(eta == 1.f, [&] {
        if_(transmission_hemisphere(surface, -surface.wo), [&] {
            result = discrete_scatter(-surface.wo, splat(Float{1.f}), Float{1.f}, ScatterFlags::Transmission);
        });
    }, [&] {
        auto cos_i = clamp(dot3(surface.wo, n), 0.f, 1.f);
        if_(cos_i > 0.f, [&] {
            auto reflectance = dielectric_fresnel(cos_i, eta);
            if_else((component < reflectance) | (reflectance >= 1.f), [&] {
                auto wi = normalized(scale(n, 2.f * cos_i) - surface.wo);
                if_(reflection_hemisphere(surface, wi), [&] {
                    result = discrete_scatter(wi, splat(reflectance), reflectance, ScatterFlags::Reflection);
                });
            }, [&] {
                auto sin2_t = maximum(1.f - cos_i * cos_i, 0.f) / (eta * eta);
                if_(sin2_t < 1.f, [&] {
                    auto cos_t = sqrt(maximum(1.f - sin2_t, 0.f));
                    auto wi = normalized(scale(surface.wo, -1.f / eta) + scale(n, cos_i / eta - cos_t));
                    if_(transmission_hemisphere(surface, wi), [&] {
                        auto transmittance = 1.f - reflectance;
                        Float3 coefficient = splat(transmittance);
                        if (mode == TransportMode::Radiance) coefficient = scale(coefficient, 1.f / (eta * eta));
                        result = discrete_scatter(wi, coefficient, transmittance, ScatterFlags::Transmission, eta);
                    });
                });
            });
        });
    });
    return result;
}

} // namespace sowilo::gpu
