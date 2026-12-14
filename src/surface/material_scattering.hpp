#pragma once
#include "core/shader.hpp"
#include "surface/layered_walk.hpp"

namespace sowilo::dsl::layered {
inline Bool composite(UInt kind) {
    return any(kind == material_tag(MaterialKind::Layered), kind == material_tag(MaterialKind::CoatedDiffuse),
               kind == material_tag(MaterialKind::CoatedConductor), kind == material_tag(MaterialKind::Mix));
}

inline Scatter sample(const MaterialResources &materials, UInt root, const Surface &surface, TransportMode mode,
                      Var<std::uint32_t> &invalid, const SpectralContext *spectral = nullptr) {
    Walk path{
        materials, root,  surface, sampling::pcg_hash(surface.scattering_seed ^ 0x72b4913du), mode, WalkPolicy::Analog,
        invalid,   false, spectral};
    $while (path.alive()) {
        path.next_vertex();
        $if (path.alive()) {
            path.scatter();
        };
    };
    Var<sowilo::Scatter> result;
    $if (all(path.depth == 0u, maximum_component(path.beta) > 0.f)) {
        const auto reflection = reflection_hemisphere(surface, path.w);
        const auto transmission = transmission_hemisphere(surface, path.w);
        $if (any(reflection, transmission)) {
            result.wi = path.w;
            result.weight = path.beta;
            result.flags = unsigned(ScatterFlags::Reflection);
            $if (transmission) {
                result.flags = unsigned(ScatterFlags::Transmission);
                result.eta = path.eta;
            };
            $if (path.continuous) {
                result.event_measure = unsigned(PdfMeasure::SolidAngle);
                result.mis_density = proxy(surface, path.w);
            } $else {
                result.event_measure = unsigned(PdfMeasure::Discrete);
                result.mis_density = discrete_pdf(1.f);
            };
        };
    };
    return result;
}

// Gamboa et al. (2020), Sec. 4.1: a transmission-only suffix connects at
// the last reflection/medium event. The no-reflection path connects at its
// first event. This excludes the duplicate transmission connections.
//
// For singular interfaces use a Guo et al. (2018) two-ended construction,
// partitioned instead at the last continuous event. The reverse suffix then
// contains only delta events (including reflections). Each continuous path
// has exactly one such split; all-delta paths belong exclusively to sample().
// Replay the suffix for each forward vertex: storage depends on graph depth,
// never on the number of internal bounces. No estimated PDF divides f.
template <WalkPolicy Suffix>
inline Float3 value(const MaterialResources &materials, UInt root, const Surface &surface, Float3 wi,
                    TransportMode mode, Var<std::uint32_t> &invalid, const SpectralContext *spectral) {
    Var result = runes::float3{};
    Walk forward{
        materials, root,  surface, sampling::pcg_hash(surface.scattering_seed ^ 0xb39418e7u), mode, WalkPolicy::Analog,
        invalid,   false, spectral};
    Var light_surface = surface;
    light_surface.wo = wi;
    const auto reverse_mode = mode == TransportMode::Radiance ? TransportMode::Importance : TransportMode::Radiance;
    $while (forward.alive()) {
        forward.next_vertex();
        $if (!forward.alive()) {
            $break;
        };
        // The replay seed is independent of the forward path and of its depth.
        Walk reverse{materials,    root,   light_surface, sampling::pcg_hash(surface.scattering_seed ^ 0x61c88647u),
                     reverse_mode, Suffix, invalid,       true,
                     spectral};
        auto segment = [&](Walk &suffix, const Medium &medium, const StackFrame &, Float target, Float cosine) {
            $if (all(forward.medium_vertex(), forward.slab == suffix.slab, abs(cosine) > 0.f)) {
                const auto probability = forward.connection_probability(suffix, true);
                const auto distance = (suffix.z - forward.z) / cosine;
                const auto length = (suffix.z - target) / cosine;
                $if (all(probability > 0.f, distance >= 0.f, distance <= length)) {
                    const auto phase = volume::phase(forward.w, -suffix.w, medium.g);
                    result = result + forward.beta * suffix.beta *
                                          (phase * exp(-distance) / (abs_preserve_negative_zero(cosine) * probability));
                };
            };
        };
        $while (reverse.alive()) {
            reverse.next_vertex(segment);
            $if (!reverse.alive()) {
                $break;
            };
            $if (all(forward.surface_vertex(), reverse.surface_vertex(), forward.leaf == reverse.leaf)) {
                const auto probability = forward.connection_probability(reverse, false);
                const auto outgoing = -reverse.w;
                Var connect = probability > 0.f;
                if constexpr (Suffix == WalkPolicy::TransmissionSuffix)
                    connect =
                        all(connect, any(reflection_hemisphere(forward.event_surface, outgoing), forward.events == 0u));
                $if (connect) {
                    const auto f = evaluate_bsdf(forward.parameters, forward.event_surface, outgoing, mode,
                                                 materials.bsdf_candidates)
                                       .f;
                    const auto geometric = abs_preserve_negative_zero(dot(forward.event_surface.ng, outgoing));
                    const auto shading = abs_preserve_negative_zero(dot(forward.event_surface.ns, outgoing));
                    $if (geometric > 0.f) {
                        result += forward.beta * reverse.beta * f * (shading / (geometric * probability));
                    };
                };
            };
            reverse.scatter();
        };
        forward.scatter();
    };
    $if (!finite3(result)) {
        invalid |= failure_bit(NumericalFailure::PathArithmetic);
    };
    return result;
}

inline Evaluation evaluate(const MaterialResources &materials, UInt root, const Surface &surface, Float3 wi,
                           TransportMode mode, Var<std::uint32_t> &invalid, const SpectralContext *spectral = nullptr) {
    Var f = runes::float3{};
    const auto node = materials.stack_nodes->read(root);
    $if ((node.flags & layer_has_continuous) != 0u) {
        $if ((node.flags & layer_has_delta) != 0u) {
            f = value<WalkPolicy::DeltaSuffix>(materials, root, surface, wi, mode, invalid, spectral);
        } $else {
            f = value<WalkPolicy::TransmissionSuffix>(materials, root, surface, wi, mode, invalid, spectral);
        };
    };
    // Connections use geometric projected solid angle. The integrator's
    // Evaluation contract applies the root shading-normal cosine instead.
    const auto shading = abs_preserve_negative_zero(dot(surface.ns, wi));
    $if (shading > 0.f) {
        f *= (abs_preserve_negative_zero(dot(surface.ng, wi)) / shading);
    } $else {
        f = runes::float3{};
    };
    $if (!finite3(f)) {
        invalid |= failure_bit(NumericalFailure::PathArithmetic);
    };
    return {f, Pdf{}, proxy(surface, wi)};
}
} // namespace sowilo::dsl::layered

namespace sowilo::dsl {
inline Evaluation evaluate_material(const MaterialResources &materials, UInt index, const BsdfParameters &parameters,
                                    const Surface &surface, Float3 wi, Var<std::uint32_t> &invalid,
                                    TransportMode mode = TransportMode::Radiance,
                                    const SpectralContext *spectral = nullptr) {
    if (!has_feature(materials.features, MaterialFeature::Layered))
        return evaluate_bsdf(parameters, surface, wi, mode, materials.bsdf_candidates);
    Var<sowilo::Evaluation> result;
    $if (layered::composite(parameters.kind)) {
        result = layered::evaluate(materials, index, surface, wi, mode, invalid, spectral);
    } $else {
        result = evaluate_bsdf(parameters, surface, wi, mode, materials.bsdf_candidates);
    };
    return result;
}

inline Scatter sample_material(const MaterialResources &materials, UInt index, const BsdfParameters &parameters,
                               const Surface &surface, Float component, Float u, Float v, Var<std::uint32_t> &invalid,
                               TransportMode mode = TransportMode::Radiance,
                               const SpectralContext *spectral = nullptr) {
    if (!has_feature(materials.features, MaterialFeature::Layered))
        return sample_bsdf(parameters, surface, component, u, v, mode, materials.bsdf_candidates);
    Var<sowilo::Scatter> result;
    $if (layered::composite(parameters.kind)) {
        result = layered::sample(materials, index, surface, mode, invalid, spectral);
    } $else {
        result = sample_bsdf(parameters, surface, component, u, v, mode, materials.bsdf_candidates);
    };
    return result;
}
} // namespace sowilo::dsl
