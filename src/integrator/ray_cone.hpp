#pragma once

#include "surface/scattering.hpp"

namespace sowilo::gpu {

// Conservative circular envelope of the differential ellipse at a locally
// planar specular interface. Curvature of interpolated normals is not modeled.
inline void scatter_ray_cone(Var<float> &width, Var<float> &spread, const Surface &surface, const Scatter &sample,
                             F continuous_broadening) {
    if_else(
        is_delta(sample),
        [&] {
            if_(transmits(sample) & (sample.eta.load() != 1.f), [&] {
                const auto ci = maximum(absolute(dot3(surface.ns.load(), surface.wo.load())), 1e-6f);
                const auto ct = maximum(absolute(dot3(surface.ns.load(), sample.wi.load())), 1e-6f);
                width.store(width.load() * maximum(Float{1.f}, ct / ci));
                spread.store(spread.load() * maximum(1.f / sample.eta.load(), ci / (sample.eta.load() * ct)));
            });
        },
        [&] { spread.store(minimum(spread.load() + continuous_broadening, 2.f)); });
}

} // namespace sowilo::gpu
