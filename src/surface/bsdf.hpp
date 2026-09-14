#pragma once

#include "surface/matte.hpp"
#include "surface/plastic.hpp"

namespace sowilo::gpu {

inline Evaluation evaluate(const BsdfParameters &m, const Surface &surface, V3 wi,
                           TransportMode mode = TransportMode::Radiance) {
    Evaluation result{Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    if_else(m.kind == 0u, [&] {
        result = evaluate_matte(m, surface, wi, mode);
    }, [&] {
        if_(m.kind == 1u, [&] { result = evaluate_plastic(m, surface, wi, mode); });
    });
    return result;
}

inline Scatter sample(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                      TransportMode mode = TransportMode::Radiance) {
    Scatter result{Float3{runes::float3{}}, Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    if_else(m.kind == 0u, [&] {
        result = sample_matte(m, surface, u, v, mode);
    }, [&] {
        if_(m.kind == 1u, [&] { result = sample_plastic(m, surface, component, u, v, mode); });
    });
    return result;
}

// Recording-time selection avoids unused material branches.
inline Evaluation evaluate_bsdf(bool plastic, const BsdfParameters &material, const Surface &surface, V3 wi) {
    return plastic ? evaluate(material, surface, wi) : evaluate_matte(material, surface, wi);
}
inline Scatter sample_bsdf(bool plastic, const BsdfParameters &material, const Surface &surface, F component, F u, F v) {
    return plastic ? sample(material, surface, component, u, v) : sample_matte(material, surface, u, v);
}

} // namespace sowilo::gpu
