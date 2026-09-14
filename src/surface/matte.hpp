#pragma once

#include "surface/scattering.hpp"
#include "sampler/warp.hpp"

namespace sowilo::gpu {

inline Evaluation evaluate_matte(const BsdfParameters &m, const Surface &surface, V3 wi,
                                 TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto co = dot3(surface.wo, frame.normal);
    auto ci = dot3(wi, frame.normal);
    Float3 f = runes::float3{};
    Float density = 0.f;
    if_((co > 0.f) & (ci > 0.f), [&] {
        f = scale(m.color, shading_correction(surface, wi, mode) / pi);
        density = ci / pi;
    });
    return {f, solid_angle_pdf(density)};
}

inline Scatter sample_matte(const BsdfParameters &m, const Surface &surface, F u, F v,
                            TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto wi = normalized(frame.world(cosine_hemisphere(u, v)));
    auto evaluation = evaluate_matte(m, surface, wi, mode);
    return {wi, evaluation.f, evaluation.pdf};
}

} // namespace sowilo::gpu
