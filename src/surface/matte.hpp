#pragma once

#include "surface/scattering.hpp"
#include "core/warp.hpp"

namespace sowilo::dsl {

inline Evaluation evaluate_matte(const BsdfParameters &m, const Surface &surface, V3 wi,
                                 TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto co = dot3(surface.wo, frame.normal);
    auto ci = dot3(wi, frame.normal);
    Var<runes::float3> f = runes::float3{};
    Var<float> density = 0.f;
    if_((co > 0.f) & (ci > 0.f) & reflection_hemisphere(surface, wi), [&] {
        f.store(scale(m.color, shading_correction(surface, wi, mode) / pi));
        density.store(ci / pi);
    });
    return {f.load(), solid_angle_pdf(density.load())};
}

inline Scatter sample_matte(const BsdfParameters &m, const Surface &surface, F u, F v,
                            TransportMode mode = TransportMode::Radiance) {
    auto frame = shading_frame(surface);
    auto wi = normalized(frame.world(cosine_hemisphere(u, v)));
    Var<sowilo::Scatter> result{null_scatter()};
    // Rejected directions retain their probability mass as null samples.
    if_(reflection_hemisphere(surface, wi), [&] {
        auto evaluation = evaluate_matte(m, surface, wi, mode);
        result.store(continuous_scatter(evaluation, surface, wi, ScatterFlags::Reflection));
    });
    return result.load();
}

} // namespace sowilo::dsl
