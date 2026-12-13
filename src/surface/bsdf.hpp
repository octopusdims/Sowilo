#pragma once

#include "surface/material_kind.hpp"
#include "surface/matte.hpp"
#include "surface/plastic.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"
#include "surface/dielectric_diffuse_transmission.hpp"
#include "surface/diffuse_transmission.hpp"
#include "surface/thin_dielectric.hpp"
#include "surface/principled.hpp"

#include <runes/dsl/callable.hpp>
#include <array>
#include <mutex>
#include <optional>

namespace sowilo::dsl {
namespace bsdf_detail {
template <MaterialKind Kind>
Evaluation evaluate(const BsdfParameters &m, const Surface &s, Float3 wi, TransportMode mode) {
    if constexpr (Kind == MaterialKind::Matte)
        return evaluate_matte(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::Plastic)
        return evaluate_plastic(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::Conductor)
        return evaluate_conductor(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::Dielectric)
        return evaluate_dielectric(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::Principled)
        return evaluate_principled(m, s, wi, mode);
    else if constexpr (Kind == MaterialKind::DielectricDiffuseTransmission)
        return evaluate_dielectric_diffuse_transmission(m, s, wi, mode);
    else {
        static_assert(Kind == MaterialKind::DiffuseTransmission);
        return evaluate_diffuse_transmission(m, s, wi, mode);
    }
}
template <MaterialKind Kind>
Scatter sample(const BsdfParameters &m, const Surface &s, Float component, Float u, Float v, TransportMode mode) {
    if constexpr (Kind == MaterialKind::Matte)
        return sample_matte(m, s, u, v, mode);
    else if constexpr (Kind == MaterialKind::Plastic)
        return sample_plastic(m, s, component, u, v, mode);
    else if constexpr (Kind == MaterialKind::Conductor)
        return sample_conductor(m, s, component, u, v, mode);
    else if constexpr (Kind == MaterialKind::Dielectric)
        return sample_dielectric(m, s, component, u, v, mode);
    else if constexpr (Kind == MaterialKind::DielectricDiffuseTransmission)
        return sample_dielectric_diffuse_transmission(m, s, component, u, v, mode);
    else if constexpr (Kind == MaterialKind::Principled)
        return sample_principled(m, s, component, u, v, mode);
    else if constexpr (Kind == MaterialKind::ThinDielectric)
        return sample_thin_dielectric(m, s, component);
    else {
        static_assert(Kind == MaterialKind::DiffuseTransmission);
        return sample_diffuse_transmission(m, s, component, u, v, mode);
    }
}

// Record one reusable semantic implementation per transport algorithm. Material
// contents and tags remain DSL inputs; preparation decides which calls survive.
template <MaterialKind Kind> const auto &evaluator(TransportMode mode) {
    using Function = Callable<sowilo::Evaluation(sowilo::BsdfParameters, sowilo::Surface, runes::float3)>;
    static std::array<std::optional<Function>, 2> functions;
    static std::mutex mutex;
    const unsigned key = unsigned(mode == TransportMode::Importance);
    const std::lock_guard lock{mutex};
    if (!functions[key])
        functions[key].emplace(
            [mode](BsdfParameters m, Surface s, Float3 wi) { return evaluate<Kind>(m, s, wi, mode); });
    return *functions[key];
}
template <MaterialKind Kind> const auto &sampler(TransportMode mode) {
    using Function = Callable<sowilo::Scatter(sowilo::BsdfParameters, sowilo::Surface, float, float, float)>;
    static std::array<std::optional<Function>, 2> functions;
    static std::mutex mutex;
    const unsigned key = unsigned(mode == TransportMode::Importance);
    const std::lock_guard lock{mutex};
    if (!functions[key])
        functions[key].emplace([mode](BsdfParameters m, Surface s, Float component, Float u, Float v) {
            return sample<Kind>(m, s, component, u, v, mode);
        });
    return *functions[key];
}
} // namespace bsdf_detail

inline Evaluation evaluate_bsdf(const BsdfParameters &material, const Surface &surface, Float3 wi,
                                TransportMode mode = TransportMode::Radiance,
                                const runes::DispatchCandidates &candidates = {}) {
    using enum MaterialKind;
    return dispatch<Matte, Plastic, Conductor, Dielectric, DiffuseTransmission, DielectricDiffuseTransmission,
                    Principled>(
        material.kind, candidates, [] { return Evaluation{}; },
        [&]<auto Kind> { return bsdf_detail::evaluator<Kind>(mode)(material, surface, wi); });
}

inline Scatter sample_bsdf(const BsdfParameters &material, const Surface &surface, Float component, Float u, Float v,
                           TransportMode mode = TransportMode::Radiance,
                           const runes::DispatchCandidates &candidates = {}) {
    using enum MaterialKind;
    return dispatch<Matte, Plastic, Conductor, Dielectric, ThinDielectric, DiffuseTransmission,
                    DielectricDiffuseTransmission, Principled>(
        material.kind, candidates, [] { return Scatter{}; },
        [&]<auto Kind> { return bsdf_detail::sampler<Kind>(mode)(material, surface, component, u, v); });
}

} // namespace sowilo::dsl
