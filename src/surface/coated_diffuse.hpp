#pragma once
#include "surface/coating.hpp"

namespace sowilo::gpu {
inline Evaluation evaluate_coated_diffuse(const BsdfParameters &m, const Surface &surface, V3 wi,
    TransportMode mode = TransportMode::Radiance, bool volumes = true) {
    return coating::evaluate(m,surface,wi,mode,false,volumes);
}
inline Scatter sample_coated_diffuse(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
    TransportMode mode = TransportMode::Radiance, bool volumes = true) {
    return coating::sample(m,surface,component,u,v,mode,false,volumes);
}
} // namespace sowilo::gpu
