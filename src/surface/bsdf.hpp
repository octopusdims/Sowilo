#pragma once

#include "scene/scene_feature.hpp"
#include "surface/matte.hpp"
#include "surface/plastic.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"
#include "surface/coating.hpp"
#include "surface/diffuse_transmission.hpp"
#include "surface/thin_dielectric.hpp"

namespace sowilo::gpu {

inline constexpr auto coating_features = mask_of({SceneFeature::CoatedDiffuse, SceneFeature::CoatedConductor});
inline constexpr auto non_matte_features =
    mask_of({SceneFeature::Plastic, SceneFeature::Conductor, SceneFeature::Dielectric, SceneFeature::CoatedDiffuse,
             SceneFeature::DiffuseTransmission, SceneFeature::CoatedConductor, SceneFeature::Interface,
             SceneFeature::ThinDielectric});

inline Evaluation evaluate_bsdf(std::uint32_t features, const BsdfParameters &material, const Surface &surface, V3 wi,
                                TransportMode mode = TransportMode::Radiance) {
    if ((features & non_matte_features) == 0) return evaluate_matte(material, surface, wi, mode);
    Evaluation result{Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    if_else(
        material.kind == 0u, [&] { result = evaluate_matte(material, surface, wi, mode); },
        [&] {
            if (has_feature(features, SceneFeature::Plastic))
                if_(material.kind == 1u, [&] { result = evaluate_plastic(material, surface, wi, mode); });
            if (has_feature(features, SceneFeature::Conductor))
                if_(material.kind == 2u, [&] { result = evaluate_conductor(material, surface, wi, mode); });
            if (has_feature(features, SceneFeature::Dielectric))
                if_(material.kind == 3u, [&] { result = evaluate_dielectric(material, surface, wi, mode); });
            if (has_feature(features, SceneFeature::CoatedDiffuse))
                if_(material.kind == 4u, [&] {
                    result = coating::evaluate(material, surface, wi, mode, false,
                                               has_feature(features, SceneFeature::LayerScattering));
                });
            if (has_feature(features, SceneFeature::DiffuseTransmission))
                if_(material.kind == 5u, [&] { result = evaluate_diffuse_transmission(material, surface, wi, mode); });
            if (has_feature(features, SceneFeature::CoatedConductor))
                if_(material.kind == 6u, [&] {
                    result = coating::evaluate(material, surface, wi, mode, true,
                                               has_feature(features, SceneFeature::LayerScattering));
                });
        });
    return result;
}

inline Scatter sample_bsdf(std::uint32_t features, const BsdfParameters &material, const Surface &surface, F component,
                           F u, F v, TransportMode mode = TransportMode::Radiance) {
    if ((features & non_matte_features) == 0) return sample_matte(material, surface, u, v, mode);
    auto result = null_scatter();
    if_else(
        material.kind == 0u, [&] { result = sample_matte(material, surface, u, v, mode); },
        [&] {
            if (has_feature(features, SceneFeature::Plastic))
                if_(material.kind == 1u, [&] { result = sample_plastic(material, surface, component, u, v, mode); });
            if (has_feature(features, SceneFeature::Conductor))
                if_(material.kind == 2u, [&] { result = sample_conductor(material, surface, component, u, v, mode); });
            if (has_feature(features, SceneFeature::Dielectric))
                if_(material.kind == 3u, [&] { result = sample_dielectric(material, surface, component, u, v, mode); });
            if (has_feature(features, SceneFeature::ThinDielectric))
                if_(material.kind == 8u, [&] { result = sample_thin_dielectric(material, surface, component); });
            if (has_feature(features, SceneFeature::CoatedDiffuse))
                if_(material.kind == 4u, [&] {
                    result = coating::sample(material, surface, component, u, v, mode, false,
                                             has_feature(features, SceneFeature::LayerScattering));
                });
            if (has_feature(features, SceneFeature::DiffuseTransmission))
                if_(material.kind == 5u,
                    [&] { result = sample_diffuse_transmission(material, surface, component, u, v, mode); });
            if (has_feature(features, SceneFeature::CoatedConductor))
                if_(material.kind == 6u, [&] {
                    result = coating::sample(material, surface, component, u, v, mode, true,
                                             has_feature(features, SceneFeature::LayerScattering));
                });
        });
    return result;
}

} // namespace sowilo::gpu
