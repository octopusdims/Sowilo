#pragma once
#include "surface/coating.hpp"

namespace sowilo::gpu {
inline Evaluation evaluate_coated_conductor(const BsdfParameters &m, const Surface &surface, V3 wi,
    TransportMode mode = TransportMode::Radiance, bool volumes = true) {
    return coating::evaluate(m,surface,wi,mode,true,volumes);
}
inline Scatter sample_coated_conductor(const BsdfParameters &m, const Surface &surface, F component, F u, F v,
    TransportMode mode = TransportMode::Radiance, bool volumes = true) {
    return coating::sample(m,surface,component,u,v,mode,true,volumes);
}
} // namespace sowilo::gpu
