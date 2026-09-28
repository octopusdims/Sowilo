#pragma once

#include "surface/scattering.hpp"

namespace sowilo::gpu {

// Conservative circular envelope of the differential ellipse at a locally
// planar specular interface. Curvature of interpolated normals is not modeled.
inline void scatter_ray_cone(Float &width, Float &spread, const Surface &surface, const Scatter &sample,
                             F continuous_broadening) {
    if_else(
        is_delta(sample),
        [&] {
            if_(transmits(sample) & (sample.eta != 1.f), [&] {
                const auto ci = maximum(absolute(dot3(surface.ns, surface.wo)), 1e-6f);
                const auto ct = maximum(absolute(dot3(surface.ns, sample.wi)), 1e-6f);
                width = width * maximum(Float{1.f}, ct / ci);
                spread = spread * maximum(1.f / sample.eta, ci / (sample.eta * ct));
            });
        },
        [&] { spread = minimum(spread + continuous_broadening, 2.f); });
}

} // namespace sowilo::gpu
