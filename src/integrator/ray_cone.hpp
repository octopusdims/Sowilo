#pragma once
#include "core/shader.hpp"

#include "surface/scattering.hpp"
#include "surface/material_feature.hpp"
#include "surface/material_kind.hpp"

namespace sowilo::dsl {

inline Float scattered_cone_spread(std::uint32_t features, const BsdfParameters &material, Float spread) {
    Var result = 1.f;
    Var alpha = material.alpha;
    if (has_feature(features, MaterialFeature::Anisotropic)) alpha = max(alpha, alpha_y(material));
    $if (any(material.kind == material_tag(MaterialKind::Plastic),
             material.kind == material_tag(MaterialKind::Conductor))) {
        result = 2.f * sqrt(alpha);
    };
    return min(spread + result, 2.f);
}

// Conservative circular envelope of the differential ellipse at a locally
// planar specular interface. Curvature of interpolated normals is not modeled.
inline constexpr float cone_min_cosine = 1e-6f;
struct ConeScale {
    Float width, spread;

    template <class T> void apply(Var<T> &w, Var<T> &s) const {
        w *= width;
        s *= spread;
    }
};

inline ConeScale refracted_cone_scale(Float cos_i, Float cos_t, Float eta) {
    const auto ci = max(abs(cos_i), cone_min_cosine);
    const auto ct = max(abs(cos_t), cone_min_cosine);
    return {max(1.f, ct / ci), max(1.f, ci / ct) / eta};
}

inline void scatter_ray_cone(Var<float> &width, Var<float> &spread, const Surface &surface, const Scatter &sample,
                             Float continuous_spread) {
    $if(is_delta(sample)) {
        $if(all(transmits(sample), sample.eta != 1.f)) {
            const auto scale =
                refracted_cone_scale(dot(surface.ns, surface.wo), dot(surface.ns, sample.wi), sample.eta);
            scale.apply(width, spread);
        };
    }
    $else { spread = continuous_spread; };
}

} // namespace sowilo::dsl
