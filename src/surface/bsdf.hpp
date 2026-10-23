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

#include <runes/dsl/callable.hpp>
#include <array>
#include <mutex>
#include <optional>

namespace sowilo::dsl {
inline constexpr auto coating_features = mask_of({MaterialFeature::CoatedDiffuse, MaterialFeature::CoatedConductor});

namespace bsdf_detail {
template <MaterialKind Kind>
Evaluation evaluate(const BsdfParameters &m, const Surface &s, V3 wi, TransportMode mode, bool scattering) {
    if constexpr (Kind == MaterialKind::Matte)
        return evaluate_matte(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::Plastic)
        return evaluate_plastic(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::Conductor)
        return evaluate_conductor(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::Dielectric)
        return evaluate_dielectric(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::DiffuseTransmission)
        return evaluate_diffuse_transmission(m, s, wi, mode);
    else
        return coating::evaluate(m, s, wi, mode, Kind == MaterialKind::CoatedConductor, scattering);
}
template <MaterialKind Kind>
Scatter sample(const BsdfParameters &m, const Surface &s, F component, F u, F v, TransportMode mode, bool scattering) {
    if constexpr (Kind == MaterialKind::Matte)
        return sample_matte(m, s, u, v, mode);
    else if constexpr (Kind == MaterialKind::Plastic)
        return sample_plastic(m, s, component, u, v, mode);
    else if constexpr (Kind == MaterialKind::Conductor)
        return sample_conductor(m, s, component, u, v, mode);
    else if constexpr (Kind == MaterialKind::Dielectric)
        return sample_dielectric(m, s, component, u, v, mode);
    else if constexpr (Kind == MaterialKind::ThinDielectric)
        return sample_thin_dielectric(m, s, component);
    else if constexpr (Kind == MaterialKind::DiffuseTransmission)
        return sample_diffuse_transmission(m, s, component, u, v, mode);
    else
        return coating::sample(m, s, component, u, v, mode, Kind == MaterialKind::CoatedConductor, scattering);
}

// Record one reusable semantic implementation per transport algorithm. Material
// contents and tags remain DSL inputs; preparation decides which calls survive.
template <MaterialKind Kind> const auto &evaluator(TransportMode mode, bool scattering) {
    using Function = Callable<sowilo::Evaluation(sowilo::BsdfParameters, sowilo::Surface, runes::float3)>;
    static std::array<std::optional<Function>, 4> functions;
    static std::mutex mutex;
    const unsigned key = unsigned(mode == TransportMode::Importance) + 2u * unsigned(scattering);
    const std::lock_guard lock{mutex};
    if (!functions[key])
        functions[key].emplace([mode, scattering](BsdfParameters m, Surface s, Float3 wi) {
            return evaluate<Kind>(m, s, wi, mode, scattering);
        });
    return *functions[key];
}
template <MaterialKind Kind> const auto &sampler(TransportMode mode, bool scattering) {
    using Function = Callable<sowilo::Scatter(sowilo::BsdfParameters, sowilo::Surface, float, float, float)>;
    static std::array<std::optional<Function>, 4> functions;
    static std::mutex mutex;
    const unsigned key = unsigned(mode == TransportMode::Importance) + 2u * unsigned(scattering);
    const std::lock_guard lock{mutex};
    if (!functions[key])
        functions[key].emplace([mode, scattering](BsdfParameters m, Surface s, Float component, Float u, Float v) {
            return sample<Kind>(m, s, component, u, v, mode, scattering);
        });
    return *functions[key];
}
} // namespace bsdf_detail

inline Evaluation evaluate_bsdf(std::uint32_t features, const BsdfParameters &material, const Surface &surface, V3 wi,
                                TransportMode mode = TransportMode::Radiance,
                                const runes::DispatchCandidates &candidates = {}) {
    const bool scattering = has_feature(features, MaterialFeature::LayerScattering);
    return dispatch(
        material.kind, candidates, [] { return Evaluation{}; },
        dispatch_case(
            material_tag(MaterialKind::Matte),
            [&] { return bsdf_detail::evaluator<MaterialKind::Matte>(mode, scattering)(material, surface, wi); }),
        dispatch_case(
            material_tag(MaterialKind::Plastic),
            [&] { return bsdf_detail::evaluator<MaterialKind::Plastic>(mode, scattering)(material, surface, wi); }),
        dispatch_case(
            material_tag(MaterialKind::Conductor),
            [&] { return bsdf_detail::evaluator<MaterialKind::Conductor>(mode, scattering)(material, surface, wi); }),
        dispatch_case(
            material_tag(MaterialKind::Dielectric),
            [&] { return bsdf_detail::evaluator<MaterialKind::Dielectric>(mode, scattering)(material, surface, wi); }),
        dispatch_case(material_tag(MaterialKind::CoatedDiffuse),
                      [&] {
                          return bsdf_detail::evaluator<MaterialKind::CoatedDiffuse>(mode, scattering)(material,
                                                                                                       surface, wi);
                      }),
        dispatch_case(material_tag(MaterialKind::DiffuseTransmission),
                      [&] {
                          return bsdf_detail::evaluator<MaterialKind::DiffuseTransmission>(mode, scattering)(
                              material, surface, wi);
                      }),
        dispatch_case(material_tag(MaterialKind::CoatedConductor), [&] {
            return bsdf_detail::evaluator<MaterialKind::CoatedConductor>(mode, scattering)(material, surface, wi);
        }));
}

inline Scatter sample_bsdf(std::uint32_t features, const BsdfParameters &material, const Surface &surface, F component,
                           F u, F v, TransportMode mode = TransportMode::Radiance,
                           const runes::DispatchCandidates &candidates = {}) {
    const bool scattering = has_feature(features, MaterialFeature::LayerScattering);
    return dispatch(
        material.kind, candidates, [] { return Scatter{}; },
        dispatch_case(material_tag(MaterialKind::Matte),
                      [&] {
                          return bsdf_detail::sampler<MaterialKind::Matte>(mode, scattering)(material, surface,
                                                                                             component, u, v);
                      }),
        dispatch_case(material_tag(MaterialKind::Plastic),
                      [&] {
                          return bsdf_detail::sampler<MaterialKind::Plastic>(mode, scattering)(material, surface,
                                                                                               component, u, v);
                      }),
        dispatch_case(material_tag(MaterialKind::Conductor),
                      [&] {
                          return bsdf_detail::sampler<MaterialKind::Conductor>(mode, scattering)(material, surface,
                                                                                                 component, u, v);
                      }),
        dispatch_case(material_tag(MaterialKind::Dielectric),
                      [&] {
                          return bsdf_detail::sampler<MaterialKind::Dielectric>(mode, scattering)(material, surface,
                                                                                                  component, u, v);
                      }),
        dispatch_case(material_tag(MaterialKind::ThinDielectric),
                      [&] {
                          return bsdf_detail::sampler<MaterialKind::ThinDielectric>(mode, scattering)(material, surface,
                                                                                                      component, u, v);
                      }),
        dispatch_case(material_tag(MaterialKind::CoatedDiffuse),
                      [&] {
                          return bsdf_detail::sampler<MaterialKind::CoatedDiffuse>(mode, scattering)(material, surface,
                                                                                                     component, u, v);
                      }),
        dispatch_case(material_tag(MaterialKind::DiffuseTransmission),
                      [&] {
                          return bsdf_detail::sampler<MaterialKind::DiffuseTransmission>(mode, scattering)(
                              material, surface, component, u, v);
                      }),
        dispatch_case(material_tag(MaterialKind::CoatedConductor), [&] {
            return bsdf_detail::sampler<MaterialKind::CoatedConductor>(mode, scattering)(material, surface, component,
                                                                                         u, v);
        }));
}

} // namespace sowilo::dsl
