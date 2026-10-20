#pragma once

#include "surface/scattering.hpp"
#include "surface/material_feature.hpp"
#include "surface/material_kind.hpp"

namespace sowilo::dsl {

inline Float scattering_broadening(std::uint32_t features, const BsdfParameters &material) {
    Var<float> result = 1.f;
    Var<float> alpha = material.alpha.load();
    if (has_feature(features, MaterialFeature::Anisotropic)) alpha.store(maximum(alpha.load(), alpha_y(material)));
    if (has_feature(features, MaterialFeature::Plastic))
        if_(material.kind.load() == material_tag(MaterialKind::Plastic),
            [&] { result.store(2.f * sqrt(alpha.load())); });
    if (has_feature(features, MaterialFeature::Conductor))
        if_(material.kind.load() == material_tag(MaterialKind::Conductor),
            [&] { result.store(2.f * sqrt(alpha.load())); });
    return result.load();
}

// Conservative circular envelope of the differential ellipse at a locally
// planar specular interface. Curvature of interpolated normals is not modeled.
inline void advance_ray_cone(Var<float> &width, Var<float> &spread, const Surface &surface, V3 wi, F eta, Bool delta,
                             Bool transmission, F continuous_broadening) {
    if_else(
        delta,
        [&] {
            if_(transmission & (eta != 1.f), [&] {
                const auto ci = maximum(absolute(dot3(surface.ns.load(), surface.wo.load())), 1e-6f);
                const auto ct = maximum(absolute(dot3(surface.ns.load(), wi)), 1e-6f);
                width.store(width.load() * maximum(Float{1.f}, ct / ci));
                spread.store(spread.load() * maximum(1.f / eta, ci / (eta * ct)));
            });
        },
        [&] { spread.store(minimum(spread.load() + continuous_broadening, 2.f)); });
}

inline void scatter_ray_cone(Var<float> &width, Var<float> &spread, const Surface &surface, const Scatter &sample,
                             F continuous_broadening) {
    advance_ray_cone(width, spread, surface, sample.wi.load(), sample.eta.load(), is_delta(sample), transmits(sample),
                     continuous_broadening);
}

} // namespace sowilo::dsl
