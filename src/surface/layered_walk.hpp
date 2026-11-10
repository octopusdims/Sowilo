#pragma once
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

inline Pdf proxy(const Surface &surface, V3 wi) { return solid_angle_pdf(absolute(dot3(surface.ng, wi)) / (2.f * pi)); }

inline BsdfParameters leaf_parameters(const MaterialResources &materials, const Node &node, const Surface &surface,
                                      const SpectralContext *spectral = nullptr) {
    const auto material = material_parameters(materials, node.source, surface, spectral);
    if (!has_feature(materials.features, MaterialFeature::Coating)) return material;
    Var<sowilo::BsdfParameters> result = material;
    if_(node.role == unsigned(LayerLeafRole::CoatTop), [&] { result.kind = material_tag(MaterialKind::Dielectric); });
    if_(node.role == unsigned(LayerLeafRole::CoatBottom), [&] {
        if_else(
            material.kind == material_tag(MaterialKind::CoatedConductor),
            [&] {
                result.kind = material_tag(MaterialKind::Conductor);
                result.alpha = node.substrate_alpha;
                result.alpha_v = node.substrate_alpha;
                if_((node.flags & layer_substrate_reflectance) != 0u, [&] {
                    const auto k = [](F r) {
                        const auto reflectance = clamp(r, 0.f, .9999f);
                        return 2.f * sqrt(reflectance / (1.f - reflectance));
                    };
                    result.absorption = make_float3(k(extract<0>(material.color)), k(extract<1>(material.color)),
                                                    k(extract<2>(material.color)));
                    result.color = splat(Float{1.f});
                });
                const auto relative = 1.f / material.eta;
                result.color = scale(result.color.load(), relative);
                result.absorption = scale(result.absorption.load(), relative);
            },
            [&] { result.kind = material_tag(MaterialKind::Matte); });
        result.eta = 1.f;
    });
    return result.load();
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
        s.wo = -w.load();
        return s.load();
    }
    void kill() {
        beta = runes::float3{};
        state = Done;
    }
    void checked_weight() {
        // Detect failures even when optional detailed numerical checks are off.
        if_(!finite3(beta.load()) | !finite3(w.load()) | !(dot3(w.load(), w.load()) > 0.f) | !isfinite(eta.load()) |
                !(eta.load() > 0.f),
            [&] {
                invalid = invalid.load() | failure_bit(NumericalFailure::PathArithmetic);
                kill();
            });
        if_(maximum_component(beta.load()) <= 0.f, [&] { state = Done; });
    }
    void roulette() {
        checked_weight();
        if_((state.load() != Done) & (events.load() >= 4u), [&] {
            Var<float> magnitude = maximum_component(beta.load());
            if (mode == TransportMode::Radiance) magnitude = magnitude.load() * eta.load() * eta.load();
            const auto survival = clamp(magnitude.load(), .05f, .95f);
            if_else(random(rng) < survival, [&] { beta = scale(beta.load(), 1.f / survival); }, [&] { kill(); });
        });
    }
    void descend() {
        const auto node = materials.stack_nodes->read(pending.load());
        if_else(
            node.kind == unsigned(LayerNodeKind::Leaf),
            [&] {
                leaf = pending.load();
                event_surface = context.load();
                event_surface.wo = -w.load();
                if (has_feature(materials.features, MaterialFeature::Coating))
                    if_(node.role == unsigned(LayerLeafRole::Material),
                        [&] { map_surface(materials, node.source, event_surface); });
                else
                    map_surface(materials, node.source, event_surface);
                parameters = leaf_parameters(materials, node, event_surface.load(), spectral);
                state = SurfaceEvent;
            },
            [&] {
                Var<sowilo::LayerFrame> frame;
                frame.node_index = pending.load();
                frame.surface = context.load();
                frame.surface.wo = -w.load();
                frame.plane = context.ng.load();
                auto enter_stack = [&] {
                    Var<sowilo::Surface> mapped = frame.surface.load();
                    if_(depth.load() > 0u, [&] { map_surface(materials, node.source, mapped); });
                    frame.surface = mapped.load();
                    if_((node.flags & layer_mirrored) != 0u, [&] {
                        frame.plane = mapped.ns.load();
                        if_(dot3(frame.plane.load(), -w.load()) < 0.f, [&] {
                            frame.plane = -frame.plane.load();
                            frame.flip = 1u;
                        });
                        const auto cg = absolute(dot3(mapped.ng.load(), w.load()));
                        const auto cs = absolute(dot3(mapped.ns.load(), w.load()));
                        if_else((cg > 0.f) & (cs > 0.f),
                                [&] {
                                    beta = scale(beta.load(), mode == TransportMode::Radiance ? cs / cg : cg / cs);
                                    if (adjoint_measure) beta = scale(beta.load(), cs / cg);
                                },
                                [&] { kill(); });
                    });
                    if_(dot3(w.load(), frame.plane.load()) > 0.f, [&] { frame.index = node.count - 1u; });
                    pending = materials.stack_interfaces->read(node.offset + frame.index.load());
                    context = child_surface(frame.load());
                };
                if (materials.mix_depth) {
                    if_else(
                        node.kind == unsigned(LayerNodeKind::Mix),
                        [&] {
                            const auto mix = materials.mixes->read(node.source);
                            const auto amount = mix_amount(materials, mix, context.load());
                            if_else(
                                random(rng) < amount,
                                [&] {
                                    frame.index = 1u;
                                    frame.probability = amount;
                                    pending = mix.second;
                                },
                                [&] {
                                    frame.index = 0u;
                                    frame.probability = 1.f - amount;
                                    pending = mix.first;
                                });
                        },
                        enter_stack);
                } else {
                    enter_stack();
                }
                frames.write(depth.load(), frame.load());
                depth = depth.load() + 1u;
            });
    }
    void return_to_parent() {
        if_else(
            depth.load() == 0u, [&] { state = Done; },
            [&] {
                const auto frame = frames.read(depth.load() - 1u);
                const auto node = materials.stack_nodes->read(frame.node_index);
                if_else(
                    node.kind == unsigned(LayerNodeKind::Mix), [&] { depth = depth.load() - 1u; },
                    [&] {
                        const auto up = dot3(w.load(), frame.plane) > 0.f;
                        const auto exits = (up & (frame.index == 0u)) | (!up & (frame.index + 1u == node.count));
                        if_else(
                            exits,
                            [&] {
                                if_((node.flags & layer_mirrored) != 0u, [&] {
                                    // Legacy coatings are opaque, two-sided
                                    // reflection closures even with a tilted map.
                                    if_(!reflection_hemisphere(frame.surface, w.load()), [&] { kill(); });
                                    const auto cg = absolute(dot3(frame.surface.ng, w.load()));
                                    const auto cs = absolute(dot3(frame.surface.ns, w.load()));
                                    if_else((cg > 0.f) & (cs > 0.f),
                                            [&] {
                                                beta = scale(beta.load(),
                                                             mode == TransportMode::Radiance ? cg / cs : cs / cg);
                                                if (adjoint_measure) beta = scale(beta.load(), cg / cs);
                                            },
                                            [&] { kill(); });
                                });
                                depth = depth.load() - 1u;
                            },
                            [&] {
                                slab = frame.index;
                                z = 0.f;
                                if_(up, [&] {
                                    slab = frame.index - 1u;
                                    z = materials.stack_media->read(node.slab_offset + slab.load()).thickness;
                                });
                                state = Flight;
                            });
                    });
            });
    }
    template <class Segment> void flight(Segment &&segment) {
        const auto frame = frames.read(depth.load() - 1u);
        const auto node = materials.stack_nodes->read(frame.node_index);
        const auto medium = materials.stack_media->read(node.slab_offset + slab.load());
        const auto cosine = dot3(w.load(), frame.plane);
        const auto up = cosine > 0.f;
        Var<float> target = medium.thickness, distance = ray_max;
        if_(medium.thickness == 0.f, [&] { distance = 0.f; });
        if_(up, [&] { target = 0.f; });
        if_(absolute(cosine) > 0.f, [&] { distance = maximum((z.load() - target.load()) / cosine, 0.f); });
        segment(*this, medium, frame, target.load(), cosine);
        Var<bool> collision = false;
        if (policy == WalkPolicy::Analog) {
            std::optional<Float3> spectral_albedo;
            if (spectral)
                spectral_albedo.emplace(splat(reflectance(spectral->resources, medium.albedo, spectral->wavelength)));
            auto albedo = [&]() -> Float3 {
                if (spectral_albedo) return *spectral_albedo;
                return medium.albedo;
            };
            if_else((maximum_component(albedo()) > 0.f) & (medium.thickness > 0.f),
                    [&] {
                        const auto free_path = -std::numbers::ln2_v<float> * log2(1.f - random(rng));
                        if_(free_path < distance.load(), [&] {
                            collision = true;
                            z = clamp(z.load() - cosine * free_path, 0.f, medium.thickness);
                            beta = beta.load() * albedo();
                            state = MediumEvent;
                        });
                    },
                    [&] { beta = scale(beta.load(), exp(-distance.load())); });
        } else {
            beta = scale(beta.load(), exp(-distance.load()));
        }
        if_(!collision.load(), [&] {
            Var<std::uint32_t> next = slab.load() + 1u;
            if_(up, [&] { next = slab.load(); });
            frames.at(depth.load() - 1u).index.store(next.load());
            pending = materials.stack_interfaces->read(node.offset + next.load());
            context = child_surface(frame);
            state = Descend;
        });
    }

  public:
    runes::PrivateArray<sowilo::LayerFrame> frames;
    Var<std::uint32_t> depth{UInt{0u}}, leaf{UInt{0u}}, slab{UInt{0u}}, events{UInt{0u}}, rng;
    Var<float> z{Float{0.f}}, eta{Float{1.f}};
    Var<runes::float3> beta{Float3{runes::float3{1, 1, 1}}}, w;
    Var<bool> continuous{Bool{false}};
    Var<sowilo::Surface> event_surface;
    Var<sowilo::BsdfParameters> parameters;

    Walk(const MaterialResources &resources, U root, const Surface &surface, U seed, TransportMode transport,
         WalkPolicy strategy, Var<std::uint32_t> &failure, bool adjoint = false,
         const SpectralContext *wavelength_context = nullptr)
        : materials{resources}, mode{transport}, policy{strategy}, adjoint_measure{adjoint},
          spectral{wavelength_context}, invalid{failure}, pending{root}, context{surface},
          frames{resources.layer_stack_depth}, rng{seed}, w{-surface.wo} {}

    Bool alive() const { return (state.load() != Done) & (maximum_component(beta.load()) > 0.f); }
    Bool surface_vertex() const { return state.load() == SurfaceEvent; }
    Bool medium_vertex() const { return state.load() == MediumEvent; }
    template <class Segment> void next_vertex(Segment &&segment) {
        while_([&] { return alive() & !surface_vertex() & !medium_vertex(); },
               [&] {
                   if_else(
                       state.load() == Descend, [&] { descend(); },
                       [&] { if_else(state.load() == Return, [&] { return_to_parent(); }, [&] { flight(segment); }); });
                   checked_weight();
               });
    }
    void next_vertex() {
        next_vertex([](auto &, const auto &, const auto &, F, F) {});
    }
    void scatter() {
        Var<bool> identity = false;
        if_else(
            surface_vertex(),
            [&] {
                const auto c = random(rng), u = random(rng), v = random(rng);
                const auto sample =
                    sample_bsdf(parameters.load(), event_surface.load(), c, u, v, mode, materials.bsdf_candidates);
                identity = ((parameters.kind.load() == material_tag(MaterialKind::Dielectric)) |
                            (parameters.kind.load() == material_tag(MaterialKind::ThinDielectric))) &
                           (parameters.eta.load() == 1.f);
                // Analytic leaves publish the measure with a valid PDF or return an empty event.
                const auto measure = sample.pdf.measure;
                const auto delta = measure == unsigned(PdfMeasure::Discrete);
                const auto supported =
                    policy == WalkPolicy::DeltaSuffix ? delta : delta | (measure == unsigned(PdfMeasure::SolidAngle));
                const auto accept =
                    policy == WalkPolicy::TransmissionSuffix ? supported & transmits(sample) : supported;
                if_else(
                    accept,
                    [&] {
                        beta = beta.load() * sample.weight;
                        // Leaf samplers integrate against their shading-normal
                        // cosine. A reverse prefix needs the adjoint with
                        // respect to the layer's geometric projected measure.
                        // This also supplies the Jacobian for tilted delta maps.
                        if (adjoint_measure) {
                            const auto so = absolute(dot3(event_surface.ns.load(), event_surface.wo.load()));
                            const auto go = absolute(dot3(event_surface.ng.load(), event_surface.wo.load()));
                            const auto si = absolute(dot3(event_surface.ns.load(), sample.wi));
                            const auto gi = absolute(dot3(event_surface.ng.load(), sample.wi));
                            if_else((go > 0.f) & (si > 0.f), [&] { beta = scale(beta.load(), (so * gi) / (go * si)); },
                                    [&] { beta = runes::float3{}; });
                        }
                        w = sample.wi;
                        eta = eta.load() * sample.eta;
                        continuous = continuous.load() | !delta;
                        state = Return;
                    },
                    [&] { kill(); });
            },
            [&] {
                const auto frame = frames.read(depth.load() - 1u);
                const auto node = materials.stack_nodes->read(frame.node_index);
                const auto medium = materials.stack_media->read(node.slab_offset + slab.load());
                const auto u = random(rng), v = random(rng);
                w = volume::sample_phase(w.load(), medium.g, u, v);
                continuous = true;
                state = Flight;
            });
        if_(!identity.load(), [&] {
            events = events.load() + 1u;
            roulette();
        });
    }

    // Matching latent mixture choices on both sides would count their PMF
    // twice. Divide it out once at the joined event; completed visits remain
    // part of each independently sampled prefix.
    Float connection_probability(const Walk &other, bool volume) const {
        Var<float> probability = 1.f;
        Var<bool> match = depth.load() == other.depth.load();
        if_(match.load(), [&] {
            for_(0u, depth.load(), 1u, [&](UInt i) {
                const auto a = frames.read(i), b = other.frames.read(i);
                const auto node = materials.stack_nodes->read(a.node_index);
                match = match.load() & (a.node_index == b.node_index) & (a.flip == b.flip);
                if_((node.flags & layer_mirrored) != 0u, [&] {
                    match = match.load() & (dot3(a.surface.ng, a.surface.wo) * dot3(b.surface.ng, b.surface.wo) > 0.f);
                });
                if (volume) {
                    if_(i + 1u < depth.load(), [&] { match = match.load() & (a.index == b.index); });
                } else {
                    match = match.load() & (a.index == b.index);
                }
                if_(node.kind == unsigned(LayerNodeKind::Mix),
                    [&] { probability = probability.load() * a.probability; });
            });
        });
        if_(!match.load(), [&] { probability = 0.f; });
        return probability.load();
    }
};
} // namespace sowilo::dsl::layered
