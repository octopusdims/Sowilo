#pragma once

#include "surface/matte.hpp"
#include "surface/plastic.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"
#include "surface/coated_diffuse.hpp"

namespace sowilo::gpu {

inline Evaluation evaluate_bsdf(bool plastic, bool conductor, bool dielectric, bool coated_diffuse, const BsdfParameters &material,
                                const Surface &surface, V3 wi, TransportMode mode = TransportMode::Radiance) {
    if (!plastic && !conductor && !dielectric && !coated_diffuse) return evaluate_matte(material, surface, wi, mode);
    Evaluation result{Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    if_else(material.kind == 0u, [&] {
        result = evaluate_matte(material, surface, wi, mode);
    }, [&] {
        if (plastic) if_(material.kind == 1u, [&] { result = evaluate_plastic(material, surface, wi, mode); });
        if (conductor) if_(material.kind == 2u, [&] { result = evaluate_conductor(material, surface, wi, mode); });
        if (dielectric) if_(material.kind == 3u, [&] { result = evaluate_dielectric(material, surface, wi, mode); });
        if (coated_diffuse) if_(material.kind == 4u, [&] { result = evaluate_coated_diffuse(material, surface, wi, mode); });
    });
    return result;
}

inline Scatter sample_bsdf(bool plastic, bool conductor, bool dielectric, bool coated_diffuse, const BsdfParameters &material,
                           const Surface &surface, F component, F u, F v,
                           TransportMode mode = TransportMode::Radiance) {
    if (!plastic && !conductor && !dielectric && !coated_diffuse) return sample_matte(material, surface, u, v, mode);
    auto result = null_scatter();
    if_else(material.kind == 0u, [&] {
        result = sample_matte(material, surface, u, v, mode);
    }, [&] {
        if (plastic) if_(material.kind == 1u, [&] { result = sample_plastic(material, surface, component, u, v, mode); });
        if (conductor) if_(material.kind == 2u, [&] { result = sample_conductor(material, surface, component, u, v, mode); });
        if (dielectric) if_(material.kind == 3u, [&] { result = sample_dielectric(material, surface, component, u, v, mode); });
        if (coated_diffuse) if_(material.kind == 4u, [&] { result = sample_coated_diffuse(material, surface, component, u, v, mode); });
    });
    return result;
}

inline Evaluation evaluate(const BsdfParameters &m, const Surface &surface, V3 wi,
                           TransportMode mode = TransportMode::Radiance) {
    return evaluate_bsdf(true, true, true, true, m, surface, wi, mode);
}

inline Scatter sample(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
                      TransportMode mode = TransportMode::Radiance) {
    return sample_bsdf(true, true, true, true, m, surface, component, u, v, mode);
}

} // namespace sowilo::gpu
