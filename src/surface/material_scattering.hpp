#pragma once
#include "surface/layered_walk.hpp"

namespace sowilo::dsl::layered {
inline Bool composite(U kind) {
    return (kind == material_tag(MaterialKind::Layered)) | (kind == material_tag(MaterialKind::CoatedDiffuse)) |
           (kind == material_tag(MaterialKind::CoatedConductor)) | (kind == material_tag(MaterialKind::Mix));
}

inline Scatter sample(const MaterialResources &materials, U root, const Surface &surface, TransportMode mode,
                      Var<std::uint32_t> &invalid, const SpectralContext *spectral = nullptr) {
    Walk path{
        materials, root,  surface, sampling::pcg_hash(surface.scattering_seed ^ 0x72b4913du), mode, WalkPolicy::Analog,
        invalid,   false, spectral};
    while_([&] { return path.alive(); },
           [&] {
               path.next_vertex();
               if_(path.alive(), [&] { path.scatter(); });
           });
    Var<sowilo::Scatter> result;
    if_((path.depth.load() == 0u) & (maximum_component(path.beta.load()) > 0.f), [&] {
        const auto reflection = reflection_hemisphere(surface, path.w.load());
        const auto transmission = transmission_hemisphere(surface, path.w.load());
        if_(reflection | transmission, [&] {
            result.wi = path.w.load();
            result.weight = path.beta.load();
            result.flags = unsigned(ScatterFlags::Reflection);
            if_(transmission, [&] {
                result.flags = unsigned(ScatterFlags::Transmission);
                result.eta = path.eta.load();
            });
            if_else(
                path.continuous.load(),
                [&] {
                    result.event_measure = unsigned(PdfMeasure::SolidAngle);
                    result.mis_density = proxy(surface, path.w.load());
                },
                [&] {
                    result.event_measure = unsigned(PdfMeasure::Discrete);
                    result.mis_density = discrete_pdf(Float{1.f});
                });
        });
    });
    return result.load();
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
inline Float3 value(const MaterialResources &materials, U root, const Surface &surface, V3 wi, TransportMode mode,
                    Var<std::uint32_t> &invalid, const SpectralContext *spectral) {
    Var<runes::float3> result = runes::float3{};
    Walk forward{
        materials, root,  surface, sampling::pcg_hash(surface.scattering_seed ^ 0xb39418e7u), mode, WalkPolicy::Analog,
        invalid,   false, spectral};
    Var<sowilo::Surface> light_surface = surface;
    light_surface.wo = wi;
    const auto reverse_mode = mode == TransportMode::Radiance ? TransportMode::Importance : TransportMode::Radiance;
    while_([&] { return forward.alive(); },
           [&] {
               forward.next_vertex();
               if_(!forward.alive(), [&] { break_(); });
               // The replay seed is independent of the forward path and of its depth.
               Walk reverse{materials,
                            root,
                            light_surface.load(),
                            sampling::pcg_hash(surface.scattering_seed ^ 0x61c88647u),
                            reverse_mode,
                            Suffix,
                            invalid,
                            true,
                            spectral};
               auto segment = [&](Walk &suffix, const Medium &medium, const StackFrame &, F target, F cosine) {
                   if_(forward.medium_vertex() & (forward.slab.load() == suffix.slab.load()) & (absolute(cosine) > 0.f),
                       [&] {
                           const auto probability = forward.connection_probability(suffix, true);
                           const auto distance = (suffix.z.load() - forward.z.load()) / cosine;
                           const auto length = (suffix.z.load() - target) / cosine;
                           if_((probability > 0.f) & (distance >= 0.f) & (distance <= length), [&] {
                               const auto phase = volume::phase(forward.w.load(), -suffix.w.load(), medium.g);
                               result =
                                   result.load() + scale(forward.beta.load() * suffix.beta.load(),
                                                         phase * exp(-distance) / (absolute(cosine) * probability));
                           });
                       });
               };
               while_([&] { return reverse.alive(); },
                      [&] {
                          reverse.next_vertex(segment);
                          if_(!reverse.alive(), [&] { break_(); });
                          if_(forward.surface_vertex() & reverse.surface_vertex() &
                                  (forward.leaf.load() == reverse.leaf.load()),
                              [&] {
                                  const auto probability = forward.connection_probability(reverse, false);
                                  const auto outgoing = -reverse.w.load();
                                  Var<bool> connect = probability > 0.f;
                                  if constexpr (Suffix == WalkPolicy::TransmissionSuffix)
                                      connect = connect.load() &
                                                (reflection_hemisphere(forward.event_surface.load(), outgoing) |
                                                 (forward.events.load() == 0u));
                                  if_(connect.load(), [&] {
                                      const auto f =
                                          evaluate_bsdf(forward.parameters.load(), forward.event_surface.load(),
                                                        outgoing, mode, materials.bsdf_candidates)
                                              .f;
                                      const auto geometric = absolute(dot3(forward.event_surface.ng.load(), outgoing));
                                      const auto shading = absolute(dot3(forward.event_surface.ns.load(), outgoing));
                                      if_(geometric > 0.f, [&] {
                                          result = result.load() + scale(forward.beta.load() * reverse.beta.load() * f,
                                                                         shading / (geometric * probability));
                                      });
                                  });
                              });
                          reverse.scatter();
                      });
               forward.scatter();
           });
    if_(!finite3(result.load()), [&] { invalid = invalid.load() | failure_bit(NumericalFailure::PathArithmetic); });
    return result.load();
}

inline Evaluation evaluate(const MaterialResources &materials, U root, const Surface &surface, V3 wi,
                           TransportMode mode, Var<std::uint32_t> &invalid, const SpectralContext *spectral = nullptr) {
    Var<runes::float3> f = runes::float3{};
    const auto node = materials.stack_nodes->read(root);
    if_((node.flags & layer_has_continuous) != 0u, [&] {
        if_else(
            (node.flags & layer_has_delta) != 0u,
            [&] { f = value<WalkPolicy::DeltaSuffix>(materials, root, surface, wi, mode, invalid, spectral); },
            [&] { f = value<WalkPolicy::TransmissionSuffix>(materials, root, surface, wi, mode, invalid, spectral); });
    });
    // Connections use geometric projected solid angle. The integrator's
    // Evaluation contract applies the root shading-normal cosine instead.
    const auto shading = absolute(dot3(surface.ns, wi));
    if_else(
        shading > 0.f, [&] { f = scale(f.load(), absolute(dot3(surface.ng, wi)) / shading); },
        [&] { f = runes::float3{}; });
    if_(!finite3(f.load()), [&] { invalid = invalid.load() | failure_bit(NumericalFailure::PathArithmetic); });
    return {f.load(), Pdf{}, proxy(surface, wi)};
}
} // namespace sowilo::dsl::layered

namespace sowilo::dsl {
inline Evaluation evaluate_material(const MaterialResources &materials, U index, const BsdfParameters &parameters,
                                    const Surface &surface, V3 wi, Var<std::uint32_t> &invalid,
                                    TransportMode mode = TransportMode::Radiance,
                                    const SpectralContext *spectral = nullptr) {
    if (!has_feature(materials.features, MaterialFeature::Layered))
        return evaluate_bsdf(parameters, surface, wi, mode, materials.bsdf_candidates);
    Var<sowilo::Evaluation> result;
    if_else(
        layered::composite(parameters.kind),
        [&] { result = layered::evaluate(materials, index, surface, wi, mode, invalid, spectral); },
        [&] { result = evaluate_bsdf(parameters, surface, wi, mode, materials.bsdf_candidates); });
    return result.load();
}

inline Scatter sample_material(const MaterialResources &materials, U index, const BsdfParameters &parameters,
                               const Surface &surface, F component, F u, F v, Var<std::uint32_t> &invalid,
                               TransportMode mode = TransportMode::Radiance,
                               const SpectralContext *spectral = nullptr) {
    if (!has_feature(materials.features, MaterialFeature::Layered))
        return sample_bsdf(parameters, surface, component, u, v, mode, materials.bsdf_candidates);
    Var<sowilo::Scatter> result;
    if_else(
        layered::composite(parameters.kind),
        [&] { result = layered::sample(materials, index, surface, mode, invalid, spectral); },
        [&] { result = sample_bsdf(parameters, surface, component, u, v, mode, materials.bsdf_candidates); });
    return result.load();
}
} // namespace sowilo::dsl
