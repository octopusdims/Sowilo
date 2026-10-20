#pragma once

#include "surface/material_kind.hpp"
#include "surface/material_feature.hpp"
#include "surface/matte.hpp"
#include "surface/plastic.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"
#include "surface/coating.hpp"
#include "surface/diffuse_transmission.hpp"
#include "surface/thin_dielectric.hpp"

namespace sowilo::dsl {
inline PlasticAbsorption plastic_absorption(std::uint32_t features) {
    if (has_feature(features, MaterialFeature::MixedPlasticAbsorption)) return PlasticAbsorption::Mixed;
    if (has_feature(features, MaterialFeature::ZeroAbsorptionPlastic)) return PlasticAbsorption::Zero;
    return PlasticAbsorption::Full;
}

inline constexpr auto coating_features = mask_of({MaterialFeature::CoatedDiffuse, MaterialFeature::CoatedConductor});
inline constexpr auto non_matte_features =
    mask_of({MaterialFeature::Plastic, MaterialFeature::Conductor, MaterialFeature::Dielectric,
             MaterialFeature::CoatedDiffuse, MaterialFeature::DiffuseTransmission, MaterialFeature::CoatedConductor,
             MaterialFeature::Interface, MaterialFeature::ThinDielectric});

inline Evaluation evaluate_bsdf(std::uint32_t features, const BsdfParameters &material, const Surface &surface, V3 wi,
                                TransportMode mode = TransportMode::Radiance) {
    if ((features & non_matte_features) == 0) return evaluate_matte(material, surface, wi, mode);
    Evaluation result{Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    if_else(
        material.kind.load() == material_tag(MaterialKind::Matte),
        [&] { result.store(evaluate_matte(material, surface, wi, mode)); },
        [&] {
            if (has_feature(features, MaterialFeature::Plastic))
                if_(material.kind.load() == material_tag(MaterialKind::Plastic),
                    [&] { result.store(evaluate_plastic(material, surface, wi, mode, plastic_absorption(features))); });
            if (has_feature(features, MaterialFeature::Conductor))
                if_(material.kind.load() == material_tag(MaterialKind::Conductor),
                    [&] { result.store(evaluate_conductor(material, surface, wi, mode)); });
            if (has_feature(features, MaterialFeature::Dielectric))
                if_(material.kind.load() == material_tag(MaterialKind::Dielectric),
                    [&] { result.store(evaluate_dielectric(material, surface, wi, mode)); });
            if (has_feature(features, MaterialFeature::CoatedDiffuse))
                if_(material.kind.load() == material_tag(MaterialKind::CoatedDiffuse), [&] {
                    result.store(coating::evaluate(material, surface, wi, mode, false,
                                                   has_feature(features, MaterialFeature::LayerScattering)));
                });
            if (has_feature(features, MaterialFeature::DiffuseTransmission))
                if_(material.kind.load() == material_tag(MaterialKind::DiffuseTransmission),
                    [&] { result.store(evaluate_diffuse_transmission(material, surface, wi, mode)); });
            if (has_feature(features, MaterialFeature::CoatedConductor))
                if_(material.kind.load() == material_tag(MaterialKind::CoatedConductor), [&] {
                    result.store(coating::evaluate(material, surface, wi, mode, true,
                                                   has_feature(features, MaterialFeature::LayerScattering)));
                });
        });
    return result;
}

inline Scatter sample_bsdf(std::uint32_t features, const BsdfParameters &material, const Surface &surface, F component,
                           F u, F v, TransportMode mode = TransportMode::Radiance) {
    if ((features & non_matte_features) == 0) return sample_matte(material, surface, u, v, mode);
    auto result = null_scatter();
    if_else(
        material.kind.load() == material_tag(MaterialKind::Matte),
        [&] { result.store(sample_matte(material, surface, u, v, mode)); },
        [&] {
            if (has_feature(features, MaterialFeature::Plastic))
                if_(material.kind.load() == material_tag(MaterialKind::Plastic),
                    [&] { result.store(sample_plastic(material, surface, component, u, v, mode, plastic_absorption(features))); });
            if (has_feature(features, MaterialFeature::Conductor))
                if_(material.kind.load() == material_tag(MaterialKind::Conductor),
                    [&] { result.store(sample_conductor(material, surface, component, u, v, mode)); });
            if (has_feature(features, MaterialFeature::Dielectric))
                if_(material.kind.load() == material_tag(MaterialKind::Dielectric),
                    [&] { result.store(sample_dielectric(material, surface, component, u, v, mode)); });
            if (has_feature(features, MaterialFeature::ThinDielectric))
                if_(material.kind.load() == material_tag(MaterialKind::ThinDielectric),
                    [&] { result.store(sample_thin_dielectric(material, surface, component)); });
            if (has_feature(features, MaterialFeature::CoatedDiffuse))
                if_(material.kind.load() == material_tag(MaterialKind::CoatedDiffuse), [&] {
                    result.store(coating::sample(material, surface, component, u, v, mode, false,
                                                 has_feature(features, MaterialFeature::LayerScattering)));
                });
            if (has_feature(features, MaterialFeature::DiffuseTransmission))
                if_(material.kind.load() == material_tag(MaterialKind::DiffuseTransmission),
                    [&] { result.store(sample_diffuse_transmission(material, surface, component, u, v, mode)); });
            if (has_feature(features, MaterialFeature::CoatedConductor))
                if_(material.kind.load() == material_tag(MaterialKind::CoatedConductor), [&] {
                    result.store(coating::sample(material, surface, component, u, v, mode, true,
                                                 has_feature(features, MaterialFeature::LayerScattering)));
                });
        });
    return result;
}

} // namespace sowilo::dsl
