#pragma once
#include "volume/segment_result.hpp"
#include <numbers>
#include <utility>
#include "volume/transmittance_function.hpp"
#include "volume/delta_tracking.hpp"
#include "volume/phase.hpp"
#include "volume/transmittance.hpp"

namespace sowilo::gpu::volume {
inline Float component_sum(V3 value) { return extract<0>(value) + extract<1>(value) + extract<2>(value); }
inline void check_proposal_mass(F mass, Var<std::uint32_t> &invalid) {
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal, !isfinite(mass) | (mass < 0.f));
}
inline Float truncated_exponential(F extinction, F length, F u) {
    const auto x = extinction * length;
    Var<float> distance = length * u;
    // Inverting the nearly uniform limit with a short series avoids 1-exp(-x)
    // cancellation. The omitted term is below FP32 precision at this threshold.
    if_else(
        x < .001f,
        [&] { distance.store(length * (u - .5f * x * u * (1.f - u) + x * x * u * (1.f - u) * (1.f - 2.f * u) / 6.f)); },
        [&] { distance.store(-log2(1.f - u * (1.f - exp(-x))) * std::numbers::ln2_v<float> / extinction); });
    return minimum(length, maximum(distance.load(), 0.f));
}

// Streaming inverse-CDF equivalent: weighted reservoir selection chooses a
// piece, then an RGB exponential mixture chooses a location. Retain
// the realized T at that location, so RRT reuses the very same function.
struct DistanceReservoir {
    // point_weight / mass is a normalized density only for observe(). After
    // observe_scattering() it is a joint quadrature/resampling denominator.
    Var<float> mass = 0.f, distance = 0.f, point_weight = 0.f;
    Var<runes::float3> transmittance = runes::float3{};
    Var<runes::float3> scattering = runes::float3{};
    // guided is the RGB weight at the start of this piece, including its prefix.
    void observe(const TransmittancePiece &piece, V3 guided, Var<std::uint32_t> &state, Var<std::uint32_t> &invalid) {
        const auto length = piece.end - piece.begin;
        const auto a = guided * attenuation_integral(piece.extinction, length);
        const auto added = component_sum(a);
        check_proposal_mass(added, invalid);
        if_((added > 0.f) & (invalid.load() == 0u), [&] {
            mass.store(mass.load() + (added));
            if_(open_random(state) * mass.load() < added, [&] {
                Var<float> pick = open_random(state) * added, rate = extract<2>(piece.extinction);
                Var<bool> selected = false;
                auto choose = [&](F m, F r) {
                    if_(!selected.load() & (pick.load() < m), [&] {
                        rate.store(r);
                        selected.store(true);
                    });
                    pick.store(pick.load() - (m));
                };
                choose(extract<0>(a), extract<0>(piece.extinction));
                choose(extract<1>(a), extract<1>(piece.extinction));
                const auto offset = truncated_exponential(rate.load(), length, open_random(state));
                distance.store(maximum(piece.begin, minimum(next_float_down(piece.end), piece.begin + offset)));
                const auto actual_offset = distance.load() - piece.begin;
                transmittance.store(piece.at(distance.load()));
                point_weight.store(component_sum(guided * exponential(piece.extinction, actual_offset)));
                SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                            !(point_weight.load() > 0.f) | !isfinite(point_weight.load()));
            });
        });
    }
    template <class Scattering, class Fluence>
    void observe_scattering(const TransmittancePiece &piece, V3 importance, Var<std::uint32_t> &state,
                            Var<std::uint32_t> &invalid, Scattering &&coefficient, Fluence &&fluence,
                            unsigned samples) {
        // Random quadrature nodes on every exponential piece avoid replacing
        // ray-local scattering by a volume-average density. Resampling the
        // weighted nodes preserves their Monte Carlo integral in expectation.
        Var<runes::float3> guided = importance * piece.prefix;
        const auto scale = maximum_component(guided.load());
        // Only the within-piece PDF cancels this scale; physical contributions
        // below and source reservoirs keep their absolute transmittance.
        if_(scale > 0.f, [&] {
            guided.store(make_float3(extract<0>(guided.load()) / scale, extract<1>(guided.load()) / scale,
                                     extract<2>(guided.load()) / scale));
        });
        for_(samples, [&](UInt) {
            DistanceReservoir node;
            node.observe(piece, guided.load(), state, invalid);
            if_((node.mass.load() > 0.f) & (invalid.load() == 0u), [&] {
                const auto sigma_s = coefficient(node.distance.load());
                const auto base_pdf = node.point_weight.load() / node.mass.load();
                const auto value =
                    component_sum(importance * node.transmittance.load() * sigma_s) * fluence(node.distance.load());
                const auto added = value / (base_pdf * float(samples));
                check_proposal_mass(added, invalid);
                if_((added > 0.f) & (invalid.load() == 0u), [&] {
                    mass.store(mass.load() + (added));
                    if_(open_random(state) * mass.load() < added, [&] {
                        distance.store(node.distance.load());
                        transmittance.store(node.transmittance.load());
                        scattering.store(sigma_s);
                        // Joint quadrature/resampling denominator, not the marginal
                        // distance PDF after integrating out all candidate nodes.
                        point_weight.store(value);
                    });
                });
            });
        });
    }
};

struct FunctionalSample {
    Collision collision;
    Var<runes::float3> emission = runes::float3{};
    Var<runes::float3> guide_factor = runes::float3{1, 1, 1};
    // N*b*p for the selected quadrature node, never a marginal distance PDF.
    // Deliberately separate from sampling::Pdf: distance MIS cannot use it.
    Var<float> joint_distance_denominator = 0.f;
    Var<float> escape_probability = 1.f; // Discrete probability, meaningful on escape.
};
struct UnitFluence {
    Float operator()(F) const { return Float{1.f}; }
};
inline Float3 absolute_components(V3 value) {
    return make_float3(absolute(extract<0>(value)), absolute(extract<1>(value)), absolute(extract<2>(value)));
}

// Sowilo extension: select uniform quadrature nodes with a replayable random
// transmittance function. The function seed depends only on ray seed and t bits;
// candidate locations and reservoir decisions use disjoint streams. Selection
// retains the exact G realization used for the numerator.
template <class Fluence>
FunctionalSample sample_functional_estimator(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                             Var<runes::float3> &beta, UInt seed, Var<std::uint32_t> &invalid,
                                             UInt medium, TransmittanceMethod method, Bool scatter, Fluence &&fluence,
                                             V3 importance, FunctionalSamplingSettings settings,
                                             const TransmittanceOptions &options) {
    auto *statistics = options.statistics;
    Walker walker(volumes, origin, direction, limit, medium, volumes.emissive, statistics, false);
    const auto original = Float3{beta.load()};
    const Float3 proposal_importance =
        settings.guide == FunctionalGuideKind::Rrt ? Float3{importance} : absolute_components(original);
    Var<std::uint32_t> candidate_state = sampling::pcg_hash(seed ^ 0x7f4a7c15u);
    Var<std::uint32_t> emission_state = sampling::pcg_hash(seed ^ 0xc2b2ae35u);
    const auto function_seed = sampling::pcg_hash(seed ^ 0x82a2b175u);
    const auto guide_seed = sampling::pcg_hash(seed ^ 0x9e3779b9u);
    RayOpticalDepth prefix;
    Var<float> collision_mass = 0.f, selected_weight = 0.f;
    Var<float> selected_distance = limit;
    Var<runes::float3> selected_numerator = runes::float3{}, selected_guide = runes::float3{};
    Var<float> emission_mass = 0.f, emission_weight = 0.f;
    Var<runes::float3> emission_numerator = runes::float3{};
    Var<runes::float3> analytic_emission = runes::float3{};
    Var<runes::float3> terminal_guide = runes::float3{1, 1, 1}, terminal_target = runes::float3{1, 1, 1};
    Var<float> t = 0.f;
    while_(
        [&] { return (t.load() < limit) & (invalid.load() == 0u); },
        [&] {
            const auto segment = walker.interval(t.load(), limit, false);
            check_interval(t.load(), segment.end.load(), invalid);
            if_(invalid.load() != 0u, [&] { break_(); });
            const auto length = segment.end.load() - t.load();
            auto value_at = [&](F position, UInt key, bool proposal = false) {
                const auto random = sampling::pcg_hash(key ^ bitcast<unsigned>(position));
                auto evaluation = options;
                if (proposal) {
                    evaluation.roulette = false;
                    return residual_ratio_transmittance(volumes, origin, direction, position, random, invalid, medium,
                                                        evaluation, float(settings.guide_rate));
                }
                // Reuse deterministic prefix integrals from the candidate traversal.
                // Each position still uses its original independent estimator stream.
                auto ray = prefix.clone();
                accumulate_optical_depth(ray, segment, position - t.load());
                evaluation.optical_depth = &ray;
                return transmittance(volumes, origin, direction, position, random, invalid, medium, method, evaluation);
            };
            auto guide_at = [&](F position) {
                return value_at(position, settings.guide == FunctionalGuideKind::Estimator ? function_seed : guide_seed,
                                settings.guide == FunctionalGuideKind::Rrt);
            };
            if_(maximum_component(segment.heterogeneous_extinction_bound.load()) == 0.f, [&] {
                // Extend a single replayable prefix analytically over a homogeneous
                // interval. Uniform nodes on a long tail can have no representable
                // sample in its nonzero-transmittance region.
                const auto prefix_guide = guide_at(t.load());
                const Float3 prefix_target =
                    settings.guide == FunctionalGuideKind::Rrt ? value_at(t.load(), function_seed) : prefix_guide;
                const auto attenuation = attenuation_integral(segment.homogeneous_extinction.load(), length);
                if (volumes.emissive)
                    analytic_emission.store(
                        analytic_emission.load() +
                        (original * prefix_target * segment.homogeneous_emission.load() * attenuation));
                ControlPolynomial control;
                control.c[0].store(segment.homogeneous_extinction.load());
                const TransmittancePiece piece{Float{t.load()}, segment.end.load(), absolute_components(prefix_guide),
                                               segment.homogeneous_extinction.load(), control.clone()};
                // Constant extinction does not imply constant scattering. Keep
                // the analytic transmittance proposal, evaluating albedo at
                // actual quadrature nodes for spatial material fields.
                if_(scatter & segment.scattering_varying.load() &
                        (maximum_component(segment.scattering_average.load()) > 0.f),
                    [&] {
                        DistanceReservoir node;
                        node.observe_scattering(
                            piece, proposal_importance, candidate_state, invalid,
                            [&](F position) { return walker.scattering(position); }, fluence,
                            settings.quadrature_samples);
                        if_((node.mass.load() > 0.f) & (invalid.load() == 0u), [&] {
                            collision_mass.store(collision_mass.load() + (node.mass.load()));
                            if_(open_random(candidate_state) * collision_mass.load() < node.mass.load(), [&] {
                                selected_distance.store(node.distance.load());
                                selected_numerator.store(original * prefix_target *
                                                         exponential(segment.homogeneous_extinction.load(),
                                                                     node.distance.load() - t.load()) *
                                                         node.scattering.load());
                                selected_guide.store(node.transmittance.load() * node.scattering.load());
                                selected_weight.store(node.point_weight.load());
                            });
                        });
                    });
                if_(scatter & !segment.scattering_varying.load() &
                        (maximum_component(segment.homogeneous_scattering.load()) > 0.f),
                    [&] {
                        DistanceReservoir node;
                        node.observe(piece,
                                     proposal_importance * absolute_components(prefix_guide) *
                                         segment.homogeneous_scattering.load(),
                                     candidate_state, invalid);
                        if_((node.mass.load() > 0.f) & (invalid.load() == 0u), [&] {
                            const auto illumination = fluence(node.distance.load());
                            const auto mass = node.mass.load() * illumination;
                            check_proposal_mass(mass, invalid);
                            collision_mass.store(collision_mass.load() + (mass));
                            if_((invalid.load() == 0u) & (open_random(candidate_state) * collision_mass.load() < mass),
                                [&] {
                                    selected_distance.store(node.distance.load());
                                    selected_numerator.store(original * prefix_target *
                                                             exponential(segment.homogeneous_extinction.load(),
                                                                         node.distance.load() - t.load()) *
                                                             segment.homogeneous_scattering.load());
                                    selected_guide.store(node.transmittance.load() *
                                                         segment.homogeneous_scattering.load());
                                    selected_weight.store(node.point_weight.load() * illumination);
                                });
                        });
                    });
                if (volumes.emissive)
                    if_(segment.grid_source_bound.load() > 0.f, [&] {
                        for_(settings.quadrature_samples, [&](UInt) {
                            DistanceReservoir node;
                            node.observe(piece, proposal_importance * absolute_components(prefix_guide), emission_state,
                                         invalid);
                            if_(node.mass.load() > 0.f, [&] {
                                const auto source = walker.grid_emission(node.distance.load());
                                const auto weight =
                                    component_sum(proposal_importance * node.transmittance.load() * source);
                                const auto mass = weight * node.mass.load() /
                                                  (node.point_weight.load() * float(settings.quadrature_samples));
                                check_proposal_mass(mass, invalid);
                                emission_mass.store(emission_mass.load() + (mass));
                                if_((invalid.load() == 0u) &
                                        (open_random(emission_state) * emission_mass.load() < mass),
                                    [&] {
                                        emission_numerator.store(original * prefix_target *
                                                                 exponential(segment.homogeneous_extinction.load(),
                                                                             node.distance.load() - t.load()) *
                                                                 source);
                                        emission_weight.store(weight);
                                    });
                            });
                        });
                    });
                terminal_guide.store(prefix_guide * exponential(segment.homogeneous_extinction.load(), length));
                terminal_target.store(prefix_target * exponential(segment.homogeneous_extinction.load(), length));
                accumulate_optical_depth(prefix, segment, length);
                t.store(segment.end.load());
                continue_();
            });
            // Keep the estimator/guide and analytic interval unchanged. A
            // certified zero heterogeneous-extinction bound makes only this
            // fallback unreachable, even when independent source fields vary.
            if (require_runtime_volumes(volumes).tables.recording.may_have_positive_heterogeneous_extinction) {
                if_(scatter & ((maximum_component(segment.scattering_average.load()) > 0.f) |
                               (maximum_component(segment.heterogeneous_extinction_bound.load()) > 0.f)),
                    [&] {
                        for_(settings.quadrature_samples, [&](UInt) {
                            const auto position = minimum(next_float_down(segment.end.load()),
                                                          t.load() + length * open_random(candidate_state));
                            const auto sigma = walker.scattering(position);
                            const auto guide = guide_at(position);
                            const Float3 target =
                                settings.guide == FunctionalGuideKind::Rrt ? value_at(position, function_seed) : guide;
                            const auto numerator = original * target * sigma;
                            const auto weight =
                                component_sum(proposal_importance * absolute_components(guide * sigma)) *
                                fluence(position);
                            const auto mass = weight * length / float(settings.quadrature_samples);
                            check_proposal_mass(mass, invalid);
                            collision_mass.store(collision_mass.load() + (mass));
                            if_((invalid.load() == 0u) & (open_random(candidate_state) * collision_mass.load() < mass),
                                [&] {
                                    selected_distance.store(position);
                                    selected_numerator.store(numerator);
                                    selected_guide.store(absolute_components(guide * sigma));
                                    selected_weight.store(weight);
                                });
                        });
                    });
                if (volumes.emissive)
                    if_((maximum_component(segment.homogeneous_emission.load()) > 0.f) |
                            (segment.grid_source_bound.load() > 0.f),
                        [&] {
                            for_(settings.quadrature_samples, [&](UInt) {
                                const auto position = minimum(next_float_down(segment.end.load()),
                                                              t.load() + length * open_random(emission_state));
                                const auto source = walker.coefficients(position).emission.load();
                                if (statistics)
                                    statistics->emission_queries.store(statistics->emission_queries.load() + (1u));
                                const auto guide = guide_at(position);
                                const Float3 target = settings.guide == FunctionalGuideKind::Rrt
                                                          ? value_at(position, function_seed)
                                                          : guide;
                                const auto numerator = original * target * source;
                                const auto weight =
                                    component_sum(proposal_importance * absolute_components(guide * source));
                                const auto mass = weight * length / float(settings.quadrature_samples);
                                check_proposal_mass(mass, invalid);
                                emission_mass.store(emission_mass.load() + (mass));
                                if_((invalid.load() == 0u) &
                                        (open_random(emission_state) * emission_mass.load() < mass),
                                    [&] {
                                        emission_numerator.store(numerator);
                                        emission_weight.store(weight);
                                    });
                            });
                        });
                if_(segment.end.load() == limit, [&] {
                    terminal_guide.store(guide_at(limit));
                    terminal_target.store(terminal_guide.load());
                    if (settings.guide == FunctionalGuideKind::Rrt)
                        terminal_target.store(value_at(limit, function_seed));
                });
                accumulate_optical_depth(prefix, segment, length);
                t.store(segment.end.load());
            }
        });
    FunctionalSample result;
    const auto escape_mass = component_sum(proposal_importance * absolute_components(terminal_guide.load()));
    const auto total = collision_mass.load() + escape_mass;
    check_proposal_mass(escape_mass, invalid);
    check_proposal_mass(total, invalid);
    check_proposal_mass(emission_mass.load(), invalid);
    result.emission.store(analytic_emission.load());
    if_((emission_mass.load() > 0.f) & (invalid.load() == 0u), [&] {
        result.emission.store(result.emission.load() +
                              (scale(emission_numerator.load(), emission_mass.load() / emission_weight.load())));
    });
    beta.store(runes::float3{});
    if_((total > 0.f) & (invalid.load() == 0u), [&] {
        result.escape_probability.store(escape_mass / total);
        if_else(
            open_random(candidate_state) * total < collision_mass.load(),
            [&] {
                result.collision.scattered.store(true);
                result.collision.distance.store(selected_distance.load());
                result.joint_distance_denominator.store(selected_weight.load() / total);
                beta.store(scale(selected_numerator.load(), 1.f / result.joint_distance_denominator.load()));
                result.guide_factor.store(selected_guide.load());
            },
            [&] {
                beta.store(scale(original * terminal_target.load(), 1.f / result.escape_probability.load()));
                result.guide_factor.store(absolute_components(terminal_guide.load()));
            });
    });
    check_tracking_weight(beta.load(), invalid);
    check_tracking_weight(result.emission.load(), invalid);
    return result;
}

// Each piece contributes N quadrature nodes with within-piece density b.
// Resampling nodes with probabilities p and dividing by N*b*p preserves the sum
// of their Monte Carlo integrals; averaging the guide recovers physical T.
// RRT reuses that guide; RT/DT estimate T independently at the selected node.
// Guide state, quadrature nodes and resampling probabilities are common to all
// modes. The strict residual bound keeps guide factors positive.
template <class Fluence = UnitFluence>
FunctionalSample sample_functional(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                   Var<runes::float3> &beta, UInt seed, Var<std::uint32_t> &invalid,
                                   UInt medium = UInt{0u}, TransmittanceMethod method = {}, Bool scatter = Bool{true},
                                   Fluence fluence = {}, V3 importance = Float3{runes::float3{1, 1, 1}},
                                   FunctionalSamplingSettings settings = {}, const TransmittanceOptions &options = {}) {
    if (!settings.guide_rate || !settings.quadrature_samples)
        throw std::invalid_argument("functional guide rate and quadrature count must be positive");
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                !finite3(importance) | (maximum_component(-importance) > 0.f) |
                                    !(maximum_component(importance) > 0.f));
    const bool has_grid = require_runtime_volumes(volumes).heterogeneous;
    auto estimator = method.kind();
    const bool tracking = estimator == TransmittanceKind::Delta || estimator == TransmittanceKind::Ratio ||
                          estimator == TransmittanceKind::ResidualDelta ||
                          estimator == TransmittanceKind::ResidualRatio;
    if (has_grid && (settings.guide == FunctionalGuideKind::Estimator || !tracking))
        return sample_functional_estimator(volumes, origin, direction, limit, beta, seed, invalid, medium, method,
                                           scatter, fluence, importance, settings, options);
    // Without grids, every method has the same analytic homogeneous pieces.
    if (!tracking) estimator = TransmittanceKind::ResidualRatio;
    auto *statistics = options.statistics;
    Walker walker(volumes, origin, direction, limit, medium, volumes.emissive, statistics);
    const auto original = Float3{beta.load()};
    const auto guide_seed = sampling::pcg_hash(seed ^ 0x82a2b175u);
    Var<std::uint32_t> proposal_state = sampling::pcg_hash(seed ^ 0x7f4a7c15u),
                       source_state = sampling::pcg_hash(seed ^ 0xc2b2ae35u);
    DistanceReservoir collision, source;
    Var<runes::float3> homogeneous_emission = runes::float3{};
    const auto terminal = transmittance_function(
        walker, limit, guide_seed, invalid, TransmittanceKind::ResidualRatio, options.control,
        [&](const TransmittancePiece &piece, const Interval &segment) {
            if_(scatter & (maximum_component(segment.scattering_average.load()) > 0.f), [&] {
                collision.observe_scattering(
                    piece, importance, proposal_state, invalid, [&](F position) { return walker.scattering(position); },
                    fluence, settings.quadrature_samples);
            });
            if (volumes.emissive) {
                homogeneous_emission.store(homogeneous_emission.load() +
                                           (piece.source_integral(segment.homogeneous_emission.load(), source_state)));
                if_(segment.grid_source_bound.load() > 0.f, [&] {
                    source.observe(piece, scale(importance, segment.grid_source_bound.load()) * piece.prefix,
                                   source_state, invalid);
                });
            }
        },
        float(settings.guide_rate));
    FunctionalSample result;
    const auto escape = component_sum(importance * terminal);
    const auto total = collision.mass.load() + escape;
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                !isfinite(total) | !isfinite(escape) | !isfinite(source.mass.load()) | (escape < 0.f) |
                                    (collision.mass.load() < 0.f) | (source.mass.load() < 0.f));
    Var<float> selected_distance = limit;
    Var<runes::float3> selected_tr = terminal, source_tr = source.transmittance.load();
    if_((total > 0.f) & (invalid.load() == 0u), [&] {
        result.escape_probability.store(escape / total);
        if_(open_random(proposal_state) * total < collision.mass.load(), [&] {
            result.collision.scattered.store(true);
            result.collision.distance.store(collision.distance.load());
            selected_distance.store(collision.distance.load());
            selected_tr.store(collision.transmittance.load());
            result.joint_distance_denominator.store(collision.point_weight.load() / total);
        });
    });
    // The separate spectral guide state follows the common RRT realization,
    // not the mode-dependent throughput. Scalar PDFs cancel when this state
    // is normalized before constructing the next distance proposal.
    const Float3 guide_tr = selected_tr.load();
    if (estimator != TransmittanceKind::ResidualRatio) {
        const auto values = evaluate_function(walker, volumes.emissive ? limit : F{selected_distance.load()},
                                              sampling::pcg_hash(seed ^ 0x9e3779b9u), invalid, estimator,
                                              selected_distance.load(), source.distance.load());
        selected_tr.store(values.first.load());
        source_tr.store(values.second.load());
        homogeneous_emission.store(values.homogeneous_emission.load());
    }
    if (volumes.emissive) {
        result.emission.store(original * homogeneous_emission.load());
        if_(source.mass.load() > 0.f, [&] {
            result.emission.store(result.emission.load() +
                                  (scale(original * source_tr.load() * walker.grid_emission(source.distance.load()),
                                         source.mass.load() / source.point_weight.load())));
        });
    }
    if_else(
        result.collision.scattered.load(),
        [&] {
            SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                        !(result.joint_distance_denominator.load() > 0.f) |
                                            !isfinite(result.joint_distance_denominator.load()));
            beta.store(scale(original * selected_tr.load() * collision.scattering.load(),
                             1.f / result.joint_distance_denominator.load()));
            result.guide_factor.store(guide_tr * collision.scattering.load());
        },
        [&] {
            result.guide_factor.store(guide_tr);
            beta.store(runes::float3{});
            if_(result.escape_probability.load() > 0.f,
                [&] { beta.store(scale(original * selected_tr.load(), 1.f / result.escape_probability.load())); });
        });
    check_tracking_weight(beta.load(), invalid);
    check_tracking_weight(result.emission.load(), invalid);
    return result;
}
// Keep conditional quadrature metadata with the functional sampler, while
// exposing the same transport/source contract to the integrator.
struct FunctionalSegmentSample {
    MediumSegmentResult segment;
    Float3 guide_factor = runes::float3{1, 1, 1};
};
template <class Fluence>
FunctionalSegmentSample sample_functional_segment(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                                  V3 incident, UInt seed, Var<std::uint32_t> &invalid, UInt medium,
                                                  TransmittanceMethod method, Bool scatter, Fluence &&fluence,
                                                  V3 importance, FunctionalSamplingSettings settings,
                                                  const TransmittanceOptions &options) {
    Var<runes::float3> beta = incident;
    const auto sample = sample_functional(volumes, origin, direction, limit, beta, seed, invalid, medium, method,
                                          scatter, std::forward<Fluence>(fluence), importance, settings, options);
    return {MediumSegmentResult{medium_continuation(sample.collision, beta.load()), sample.emission.load(), {}},
            sample.guide_factor.load()};
}
} // namespace sowilo::gpu::volume
