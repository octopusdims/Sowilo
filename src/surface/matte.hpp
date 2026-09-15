#pragma once

#include "surface/scattering.hpp"
#include "sampling/warp.hpp"

namespace sowilo::gpu {

inline Evaluation evaluate_matte(const BsdfParameters &m, const Surface &surface, V3 wi,
                                 TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto co = dot3(surface.wo, frame.normal);
    auto ci = dot3(wi, frame.normal);
    Float3 f = runes::float3{};
    Float density = 0.f;
    if_((co > 0.f) & (ci > 0.f) & reflection_hemisphere(surface, wi), [&] {
        f = scale(m.color, shading_correction(surface, wi, mode) / pi);
        density = ci / pi;
    });
    return {f, solid_angle_pdf(density)};
}

inline Scatter sample_matte(const BsdfParameters &m, const Surface &surface, F u, F v,
                            TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto wi = normalized(frame.world(cosine_hemisphere(u, v)));
    Scatter result{Float3{runes::float3{}}, Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    // Rejected directions retain their probability mass as null samples.
    if_(reflection_hemisphere(surface, wi), [&] {
        auto evaluation = evaluate_matte(m, surface, wi, mode);
        result.wi = wi;
        result.f = evaluation.f;
        result.pdf = evaluation.pdf;
    });
    return result;
}

} // namespace sowilo::gpu
