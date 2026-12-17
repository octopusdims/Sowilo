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
#include <runes/dsl/dispatch.hpp>

namespace sowilo::dsl {
namespace bsdf_detail {
template <MaterialKind Kind, auto Evaluate, auto Sample> struct Implementation {
    static constexpr auto tag = Kind;
    static constexpr auto evaluate = Evaluate;
    static constexpr auto sample = Sample;
};

inline Scatter matte(const BsdfParameters &m, const Surface &s, Float, Float u, Float v, TransportMode mode) {
    return sample_matte(m, s, u, v, mode);
}
inline Scatter thin(const BsdfParameters &m, const Surface &s, Float component, Float, Float, TransportMode mode) {
    return sample_thin_dielectric(m, s, component, mode);
}

// Thin glass has only a discrete sampler. The evaluation table omits its tag.
using Materials = DispatchTable<
    Implementation<MaterialKind::Matte, evaluate_matte, matte>,
    Implementation<MaterialKind::Plastic, evaluate_plastic, sample_plastic>,
    Implementation<MaterialKind::Conductor, evaluate_conductor, sample_conductor>,
    Implementation<MaterialKind::Dielectric, evaluate_dielectric, sample_dielectric>,
    Implementation<MaterialKind::ThinDielectric, nullptr, thin>,
    Implementation<MaterialKind::DiffuseTransmission, evaluate_diffuse_transmission, sample_diffuse_transmission>,
    Implementation<MaterialKind::DielectricDiffuseTransmission, evaluate_dielectric_diffuse_transmission,
                   sample_dielectric_diffuse_transmission>,
    Implementation<MaterialKind::Principled, evaluate_principled, sample_principled>>;

template <class M>
concept Evaluable = requires(BsdfParameters m, Surface s, Float3 wi, TransportMode mode) {
    { M::evaluate(m, s, wi, mode) } -> std::same_as<Evaluation>;
};

// These device bodies capture no scene state. Initialize each only when its
// implementation is admitted during recording. Preparation still owns inlining.
template <Evaluable M, TransportMode Mode> const auto &evaluator() {
    static const Callable function = [](BsdfParameters m, Surface s, Float3 wi) { return M::evaluate(m, s, wi, Mode); };
    return function;
}
template <class M, TransportMode Mode> const auto &sampler() {
    static const Callable function = [](BsdfParameters m, Surface s, Float component, Float u, Float v) {
        return M::sample(m, s, component, u, v, Mode);
    };
    return function;
}
} // namespace bsdf_detail

inline Evaluation evaluate_bsdf(const BsdfParameters &material, const Surface &surface, Float3 wi,
                                TransportMode mode = TransportMode::Radiance,
                                const runes::DispatchCandidates &candidates = {}) {
    return bsdf_detail::Materials::dispatch(
        material.kind, candidates, [] { return Evaluation{}; },
        [&]<bsdf_detail::Evaluable M> {
            const auto &evaluate = mode == TransportMode::Importance
                                       ? bsdf_detail::evaluator<M, TransportMode::Importance>()
                                       : bsdf_detail::evaluator<M, TransportMode::Radiance>();
            return evaluate(material, surface, wi);
        });
}

inline Scatter sample_bsdf(const BsdfParameters &material, const Surface &surface, Float component, Float u, Float v,
                           TransportMode mode = TransportMode::Radiance,
                           const runes::DispatchCandidates &candidates = {}) {
    return bsdf_detail::Materials::dispatch(
        material.kind, candidates, [] { return Scatter{}; },
        [&]<class M> {
            const auto &sample = mode == TransportMode::Importance
                                     ? bsdf_detail::sampler<M, TransportMode::Importance>()
                                     : bsdf_detail::sampler<M, TransportMode::Radiance>();
            return sample(material, surface, component, u, v);
        });
}

} // namespace sowilo::dsl
