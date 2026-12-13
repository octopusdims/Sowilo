#pragma once
#include "core/shader.hpp"

#include "surface/scattering.hpp"
#include "surface/material_feature.hpp"
#include "surface/material_kind.hpp"

namespace sowilo::dsl {

inline Float scattering_broadening(std::uint32_t features, const BsdfParameters &material) {
    Var result = 1.f;
    Var alpha = material.alpha;
    if (has_feature(features, MaterialFeature::Anisotropic)) alpha = maximum(alpha, alpha_y(material));
    $if (any(material.kind == material_tag(MaterialKind::Plastic),
             material.kind == material_tag(MaterialKind::Conductor))) {
        result = 2.f * sqrt(alpha);
    };
    return result;
}

// Conservative circular envelope of the differential ellipse at a locally
// planar specular interface. Curvature of interpolated normals is not modeled.
inline void advance_ray_cone(Var<float> &width, Var<float> &spread, const Surface &surface, Float3 wi, Float eta,
                             Bool delta, Bool transmission, Float continuous_broadening) {
    $if (delta) {
        $if (all(transmission, eta != 1.f)) {
            const auto ci = maximum(absolute(dot3(surface.ns, surface.wo)), 1e-6f);
            const auto ct = maximum(absolute(dot3(surface.ns, wi)), 1e-6f);
            width *= maximum(Float{1.f}, ct / ci);
            spread *= maximum(1.f / eta, ci / (eta * ct));
        };
    } $else {
        spread = minimum(spread + continuous_broadening, 2.f);
    };
}

inline void scatter_ray_cone(Var<float> &width, Var<float> &spread, const Surface &surface, const Scatter &sample,
                             Float continuous_broadening) {
    advance_ray_cone(width, spread, surface, sample.wi, sample.eta, is_delta(sample), transmits(sample),
                     continuous_broadening);
}

} // namespace sowilo::dsl
