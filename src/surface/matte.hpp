#pragma once
#include "core/shader.hpp"

#include "surface/scattering.hpp"
#include "core/warp.hpp"

namespace sowilo::dsl {

inline Evaluation evaluate_matte(const BsdfParameters &m, const Surface &surface, Float3 wi,
                                 TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto co = dot(surface.wo, frame.normal);
    auto ci = dot(wi, frame.normal);
    Var f = runes::float3{};
    Var density = 0.f;
    $if (all(co > 0.f, ci > 0.f, reflection_hemisphere(surface, wi))) {
        f = m.color * (shading_correction(surface, wi, mode) / pi);
        density = ci / pi;
    };
    return {f, solid_angle_pdf(density)};
}

inline Scatter sample_matte(const BsdfParameters &m, const Surface &surface, Float u, Float v,
                            TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto wi = normalize_safe(frame.world(cosine_hemisphere(u, v)), 1e-30f);
    Var result = null_scatter();
    // Rejected directions retain their probability mass as null samples.
    $if (reflection_hemisphere(surface, wi)) {
        auto evaluation = evaluate_matte(m, surface, wi, mode);
        result = continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection);
    };
    return result;
}

} // namespace sowilo::dsl
