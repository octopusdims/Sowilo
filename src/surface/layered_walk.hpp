#pragma once
#include "core/shader.hpp"
#include "core/pcg.hpp"
#include "phasefunction/phase.hpp"
#include "surface/bsdf.hpp"
#include "surface/mapping.hpp"
#include <numbers>
#include "core/numerical_diagnostics.hpp"
#include <runes/dsl/local.hpp>
#include <optional>

namespace sowilo::dsl::layered {
using Node = Value<sowilo::LayerNode>;
using Medium = Value<sowilo::LayerMedium>;
using StackFrame = Value<sowilo::LayerFrame>;
enum class WalkPolicy { Analog, TransmissionSuffix, DeltaSuffix };

inline Pdf proxy(const Surface &surface, Float3 wi) {
    return solid_angle_pdf(abs_preserve_negative_zero(dot(surface.ng, wi)) / (2.f * pi));
}

inline BsdfParameters leaf_parameters(const MaterialResources &materials, const Node &node, const Surface &surface,
                                      const SpectralContext *spectral = nullptr) {
    const auto material = material_parameters(materials, node.source, surface, spectral);
    if (!has_feature(materials.features, MaterialFeature::Coating)) return material;
    Var result = material;
    $if (node.role == unsigned(LayerLeafRole::CoatTop)) {
        result.kind = material_tag(MaterialKind::Dielectric);
    };
    $if (node.role == unsigned(LayerLeafRole::CoatBottom)) {
        $if (material.kind == material_tag(MaterialKind::CoatedConductor)) {
            result.kind = material_tag(MaterialKind::Conductor);
            result.alpha = node.substrate_alpha;
            result.alpha_v = node.substrate_alpha;
            $if ((node.flags & layer_substrate_reflectance) != 0u) {
                const auto k = [](Float r) {
                    const auto reflectance = clamp(r, 0.f, .9999f);
                    return 2.f * sqrt(reflectance / (1.f - reflectance));
                };
                result.absorption = make_float3(k(material.color.x), k(material.color.y), k(material.color.z));
                result.color = Float3{1.f};
            };
            const auto relative = 1.f / material.eta;
            result.color *= relative;
            result.absorption *= relative;
        } $else {
            result.kind = material_tag(MaterialKind::Matte);
        };
        result.eta = 1.f;
    };
    return result;
}

// The graph stack records *active occurrences*, including mixture choices.
// Re-entering a mixture resamples it. A repeated material ID at two different
// interface positions is not the same physical interface.
class Walk {
    enum State : unsigned { Descend, SurfaceEvent, Flight, MediumEvent, Return, Done };
    const MaterialResources &materials;
    TransportMode mode;
    WalkPolicy policy;
    bool adjoint_measure;
    const SpectralContext *spectral;
    Var<std::uint32_t> &invalid;
    Var<std::uint32_t> state{UInt{Descend}}, pending;
    Var<sowilo::Surface> context;

    Surface child_surface(const StackFrame &frame) {
        Var<sowilo::Surface> s = frame.surface;
        s.ng = frame.plane;
        s.wo = -w;
        return s;
    }
    void kill() {
        beta = runes::float3{};
        state = Done;
    }
    void checked_weight() {
        // Detect failures even when optional detailed numerical checks are off.
        $if (any(!finite3(beta), !finite3(w), !(dot(w, w) > 0.f), !isfinite(eta), !(eta > 0.f))) {
            invalid |= failure_bit(NumericalFailure::PathArithmetic);
            kill();
        };
        $if (maximum_component(beta) <= 0.f) {
            state = Done;
        };
    }
    void roulette() {
        checked_weight();
        $if (all(state != Done, events >= 4u)) {
            Var magnitude = maximum_component(beta);
            if (mode == TransportMode::Radiance) magnitude = magnitude * eta * eta;
            const auto survival = clamp(magnitude, .05f, .95f);
            $if (random(rng) < survival) {
                beta *= (1.f / survival);
            } $else {
                kill();
            };
        };
    }
    void descend() {
        const auto node = materials.stack_nodes->read(pending);
        $if (node.kind == unsigned(LayerNodeKind::Leaf)) {
            leaf = pending;
            event_surface = context;
            event_surface.wo = -w;
            if (has_feature(materials.features, MaterialFeature::Coating))
                $if (node.role == unsigned(LayerLeafRole::Material)) {
                    map_surface(materials, node.source, event_surface);
                }; else
                    map_surface(materials, node.source, event_surface);
            parameters = leaf_parameters(materials, node, event_surface, spectral);
            state = SurfaceEvent;
        } $else {
            Var<sowilo::LayerFrame> frame;
            frame.node_index = pending;
            frame.surface = context;
            frame.surface.wo = -w;
            frame.plane = context.ng;
            auto enter_stack = [&] {
                Var mapped = def(frame.surface);
                $if (depth > 0u) {
                    map_surface(materials, node.source, mapped);
                };
                frame.surface = mapped;
                $if ((node.flags & layer_mirrored) != 0u) {
                    frame.plane = mapped.ns;
                    $if (dot(frame.plane, -w) < 0.f) {
                        frame.plane = -frame.plane;
                        frame.flip = 1u;
                    };
                    const auto cg = abs_preserve_negative_zero(dot(mapped.ng, w));
                    const auto cs = abs_preserve_negative_zero(dot(mapped.ns, w));
                    $if (all(cg > 0.f, cs > 0.f)) {
                        beta *= (mode == TransportMode::Radiance ? cs / cg : cg / cs);
                        if (adjoint_measure) beta *= (cs / cg);
                    } $else {
                        kill();
                    };
                };
                $if (dot(w, frame.plane) > 0.f) {
                    frame.index = node.count - 1u;
                };
                pending = materials.stack_interfaces->read(node.offset + frame.index);
                context = child_surface(frame);
            };
            if (materials.mix_depth) {
                $if (node.kind == unsigned(LayerNodeKind::Mix)) {
                    const auto mix = materials.mixes->read(node.source);
                    const auto amount = mix_amount(materials, mix, context);
                    $if (random(rng) < amount) {
                        frame.index = 1u;
                        frame.probability = amount;
                        pending = mix.second;
                    } $else {
                        frame.index = 0u;
                        frame.probability = 1.f - amount;
                        pending = mix.first;
                    };
                } $else {
                    enter_stack();
                };
            } else {
                enter_stack();
            }
            frames.write(depth, frame);
            depth += 1u;
        };
    }
    void return_to_parent() {
        $if (depth == 0u) {
            state = Done;
        } $else {
            const auto frame = frames.read(depth - 1u);
            const auto node = materials.stack_nodes->read(frame.node_index);
            $if (node.kind == unsigned(LayerNodeKind::Mix)) {
                depth -= 1u;
            } $else {
                const auto up = dot(w, frame.plane) > 0.f;
                const auto exits = any(all(up, frame.index == 0u), all(!up, frame.index + 1u == node.count));
                $if (exits) {
                    $if ((node.flags & layer_mirrored) != 0u) {
                        // Legacy coatings are opaque, two-sided
                        // reflection closures even with a tilted map.
                        $if (!reflection_hemisphere(frame.surface, w)) {
                            kill();
                        };
                        const auto cg = abs_preserve_negative_zero(dot(frame.surface.ng, w));
                        const auto cs = abs_preserve_negative_zero(dot(frame.surface.ns, w));
                        $if (all(cg > 0.f, cs > 0.f)) {
                            beta *= (mode == TransportMode::Radiance ? cg / cs : cs / cg);
                            if (adjoint_measure) beta *= (cg / cs);
                        } $else {
                            kill();
                        };
                    };
                    depth -= 1u;
                } $else {
                    slab = frame.index;
                    z = 0.f;
                    $if (up) {
                        slab = frame.index - 1u;
                        z = materials.stack_media->read(node.slab_offset + slab).thickness;
                    };
                    state = Flight;
                };
            };
        };
    }
    template <class Segment> void flight(Segment &&segment) {
        const auto frame = frames.read(depth - 1u);
        const auto node = materials.stack_nodes->read(frame.node_index);
        const auto medium = materials.stack_media->read(node.slab_offset + slab);
        const auto cosine = dot(w, frame.plane);
        const auto up = cosine > 0.f;
        Var target = medium.thickness, distance = ray_max;
        $if (medium.thickness == 0.f) {
            distance = 0.f;
        };
        $if (up) {
            target = 0.f;
        };
        $if (abs(cosine) > 0.f) {
            distance = max((z - target) / cosine, 0.f);
        };
        segment(*this, medium, frame, target, cosine);
        Var collision = false;
        if (policy == WalkPolicy::Analog) {
            std::optional<Float3> spectral_albedo;
            if (spectral)
                spectral_albedo.emplace(Float3{reflectance(spectral->resources, medium.albedo, spectral->wavelength)});
            auto albedo = [&]() -> Float3 {
                if (spectral_albedo) return *spectral_albedo;
                return medium.albedo;
            };
            $if (all(maximum_component(albedo()) > 0.f, medium.thickness > 0.f)) {
                const auto free_path = -std::numbers::ln2_v<float> * log2(1.f - random(rng));
                $if (free_path < distance) {
                    collision = true;
                    z = clamp(z - cosine * free_path, 0.f, medium.thickness);
                    beta *= albedo();
                    state = MediumEvent;
                };
            } $else {
                beta *= exp(-distance);
            };
        } else {
            beta *= exp(-distance);
        }
        $if (!collision) {
            Var next = slab + 1u;
            $if (up) {
                next = slab;
            };
            frames.at(depth - 1u).index.store(next);
            pending = materials.stack_interfaces->read(node.offset + next);
            context = child_surface(frame);
            state = Descend;
        };
    }

  public:
    runes::PrivateArray<sowilo::LayerFrame> frames;
    Var<std::uint32_t> depth{0u}, leaf{0u}, slab{0u}, events{0u}, rng;
    Var<float> z{0.f}, eta{1.f};
    Var<runes::float3> beta{Float3{1.f}}, w;
    Var<bool> continuous{false};
    Var<sowilo::Surface> event_surface;
    Var<sowilo::BsdfParameters> parameters;

    Walk(const MaterialResources &resources, UInt root, const Surface &surface, UInt seed, TransportMode transport,
         WalkPolicy strategy, Var<std::uint32_t> &failure, bool adjoint = false,
         const SpectralContext *wavelength_context = nullptr)
        : materials{resources}, mode{transport}, policy{strategy}, adjoint_measure{adjoint},
          spectral{wavelength_context}, invalid{failure}, pending{root}, context{surface},
          frames{resources.layer_stack_depth}, rng{seed}, w{-surface.wo} {}

    Bool alive() const { return all(state != Done, maximum_component(beta) > 0.f); }
    Bool surface_vertex() const { return state == SurfaceEvent; }
    Bool medium_vertex() const { return state == MediumEvent; }
    template <class Segment> void next_vertex(Segment &&segment) {
        $while (all(alive(), !surface_vertex(), !medium_vertex())) {
            $if (state == Descend) {
                descend();
            } $else {
                $if (state == Return) {
                    return_to_parent();
                } $else {
                    flight(segment);
                };
            };
            checked_weight();
        };
    }
    void next_vertex() {
        next_vertex([](auto &, const auto &, const auto &, Float, Float) {});
    }
    void scatter() {
        Var identity = false;
        $if (surface_vertex()) {
            const auto c = random(rng), u = random(rng), v = random(rng);
            const auto sample = sample_bsdf(parameters, event_surface, c, u, v, mode, materials.bsdf_candidates);
            identity = all(any(parameters.kind == material_tag(MaterialKind::Dielectric),
                               parameters.kind == material_tag(MaterialKind::ThinDielectric)),
                           parameters.eta == 1.f);
            // Analytic leaves publish the measure with a valid PDF or return an empty event.
            const auto measure = sample.pdf.measure;
            const auto delta = measure == unsigned(PdfMeasure::Discrete);
            const auto supported =
                policy == WalkPolicy::DeltaSuffix ? delta : any(delta, measure == unsigned(PdfMeasure::SolidAngle));
            const auto accept =
                policy == WalkPolicy::TransmissionSuffix ? all(supported, transmits(sample)) : supported;
            $if (accept) {
                beta *= sample.weight;
                // Leaf samplers integrate against their shading-normal
                // cosine. A reverse prefix needs the adjoint with
                // respect to the layer's geometric projected measure.
                // This also supplies the Jacobian for tilted delta maps.
                if (adjoint_measure) {
                    const auto so = abs_preserve_negative_zero(dot(event_surface.ns, event_surface.wo));
                    const auto go = abs_preserve_negative_zero(dot(event_surface.ng, event_surface.wo));
                    const auto si = abs_preserve_negative_zero(dot(event_surface.ns, sample.wi));
                    const auto gi = abs_preserve_negative_zero(dot(event_surface.ng, sample.wi));
                    $if (all(go > 0.f, si > 0.f)) {
                        beta *= ((so * gi) / (go * si));
                    } $else {
                        beta = runes::float3{};
                    };
                }
                w = sample.wi;
                eta *= sample.eta;
                continuous = any(continuous, !delta);
                state = Return;
            } $else {
                kill();
            };
        } $else {
            const auto frame = frames.read(depth - 1u);
            const auto node = materials.stack_nodes->read(frame.node_index);
            const auto medium = materials.stack_media->read(node.slab_offset + slab);
            const auto u = random(rng), v = random(rng);
            w = volume::sample_phase(w, medium.g, u, v);
            continuous = true;
            state = Flight;
        };
        $if (!identity) {
            events += 1u;
            roulette();
        };
    }

    // Matching latent mixture choices on both sides would count their PMF
    // twice. Divide it out once at the joined event; completed visits remain
    // part of each independently sampled prefix.
    Float connection_probability(const Walk &other, bool volume) const {
        Var probability = 1.f;
        Var match = depth == other.depth;
        $if (match) {
            $for (i, depth) {
                const auto a = frames.read(i), b = other.frames.read(i);
                const auto node = materials.stack_nodes->read(a.node_index);
                match = all(match, a.node_index == b.node_index, a.flip == b.flip);
                $if ((node.flags & layer_mirrored) != 0u) {
                    match = all(match, dot(a.surface.ng, a.surface.wo) * dot(b.surface.ng, b.surface.wo) > 0.f);
                };
                if (volume) {
                    $if (i + 1u < depth) {
                        match = all(match, a.index == b.index);
                    };
                } else {
                    match = all(match, a.index == b.index);
                }
                $if (node.kind == unsigned(LayerNodeKind::Mix)) {
                    probability *= a.probability;
                };
            };
        };
        $if (!match) {
            probability = 0.f;
        };
        return probability;
    }
};
} // namespace sowilo::dsl::layered
