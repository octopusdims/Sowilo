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
inline void check_proposal_mass(F mass, UInt &invalid) {
    if_(!isfinite(mass) | (mass < 0.f), [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
}
inline Float truncated_exponential(F extinction, F length, F u) {
    const auto x = extinction * length;
    Float distance = length * u;
    // Inverting the nearly uniform limit with a short series avoids 1-exp(-x)
    // cancellation. The omitted term is below FP32 precision at this threshold.
    if_else(
        x < .001f,
        [&] { distance = length * (u - .5f * x * u * (1.f - u) + x * x * u * (1.f - u) * (1.f - 2.f * u) / 6.f); },
        [&] { distance = -log2(1.f - u * (1.f - exp(-x))) * std::numbers::ln2_v<float> / extinction; });
    return minimum(length, maximum(distance, 0.f));
}

// Streaming inverse-CDF equivalent: weighted reservoir selection chooses a
// piece, then an RGB exponential mixture chooses a location. Retain
// the realized T at that location, so RRT reuses the very same function.
struct DistanceReservoir {
    // point_weight / mass is a normalized density only for observe(). After
    // observe_scattering() it is a joint quadrature/resampling denominator.
    Float mass = 0.f, distance = 0.f, point_weight = 0.f;
    Float3 transmittance = runes::float3{};
    Float3 scattering = runes::float3{};
    // guided is the RGB weight at the start of this piece, including its prefix.
    void observe(const TransmittancePiece &piece, V3 guided, UInt &state, UInt &invalid) {
        const auto length = piece.end - piece.begin;
        const auto a = guided * attenuation_integral(piece.extinction, length);
        const auto added = component_sum(a);
        check_proposal_mass(added, invalid);
        if_((added > 0.f) & (invalid == 0u), [&] {
            mass += added;
            if_(open_random(state) * mass < added, [&] {
                Float pick = open_random(state) * added, rate = extract<2>(piece.extinction);
                Bool selected = false;
                auto choose = [&](F m, F r) {
                    if_(!selected & (pick < m), [&] {
                        rate = r;
                        selected = true;
                    });
                    pick -= m;
                };
                choose(extract<0>(a), extract<0>(piece.extinction));
                choose(extract<1>(a), extract<1>(piece.extinction));
                const auto offset = truncated_exponential(rate, length, open_random(state));
                distance = maximum(piece.begin, minimum(next_float_down(piece.end), piece.begin + offset));
                const auto actual_offset = distance - piece.begin;
                transmittance = piece.at(distance);
                point_weight = component_sum(guided * exponential(piece.extinction, actual_offset));
                if_(!(point_weight > 0.f) | !isfinite(point_weight),
                    [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
            });
        });
    }
    template <class Scattering, class Fluence>
    void observe_scattering(const TransmittancePiece &piece, V3 importance, UInt &state, UInt &invalid,
                            Scattering &&coefficient, Fluence &&fluence, unsigned samples) {
        // Random quadrature nodes on every exponential piece avoid replacing
        // ray-local scattering by a volume-average density. Resampling the
        // weighted nodes preserves their Monte Carlo integral in expectation.
        Float3 guided = importance * piece.prefix;
        const auto scale = maximum_component(guided);
        // Only the within-piece PDF cancels this scale; physical contributions
        // below and source reservoirs keep their absolute transmittance.
        if_(scale > 0.f, [&] {
            guided = make_float3(extract<0>(guided) / scale, extract<1>(guided) / scale, extract<2>(guided) / scale);
        });
        for_(samples, [&](UInt) {
            DistanceReservoir node;
            node.observe(piece, guided, state, invalid);
            if_((node.mass > 0.f) & (invalid == 0u), [&] {
                const auto sigma_s = coefficient(node.distance);
                const auto base_pdf = node.point_weight / node.mass;
                const auto value = component_sum(importance * node.transmittance * sigma_s) * fluence(node.distance);
                const auto added = value / (base_pdf * float(samples));
                check_proposal_mass(added, invalid);
                if_((added > 0.f) & (invalid == 0u), [&] {
                    mass += added;
                    if_(open_random(state) * mass < added, [&] {
                        distance = node.distance;
                        transmittance = node.transmittance;
                        scattering = sigma_s;
                        // Joint quadrature/resampling denominator, not the marginal
                        // distance PDF after integrating out all candidate nodes.
                        point_weight = value;
                    });
                });
            });
        });
    }
};

struct FunctionalSample {
    Collision collision;
    Float3 emission = runes::float3{};
    Float3 guide_factor = runes::float3{1, 1, 1};
    // N*b*p for the selected quadrature node, never a marginal distance PDF.
    // Deliberately separate from sampling::Pdf: distance MIS cannot use it.
    Float joint_distance_denominator = 0.f;
    Float escape_probability = 1.f; // Discrete probability, meaningful on escape.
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
FunctionalSample sample_functional_estimator(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, Float3 &beta,
                                             UInt seed, UInt &invalid, UInt medium, TransmittanceMethod method,
                                             Bool scatter, Fluence &&fluence, V3 importance,
                                             FunctionalSamplingSettings settings, const TransmittanceOptions &options) {
    auto *statistics = options.statistics;
    Walker walker(volumes, origin, direction, limit, medium, volumes.emissive, statistics, false);
    const auto original = Float3{beta};
    const Float3 proposal_importance =
        settings.guide == FunctionalGuideKind::Rrt ? Float3{importance} : absolute_components(original);
    UInt candidate_state = sampling::pcg_hash(seed ^ 0x7f4a7c15u);
    UInt emission_state = sampling::pcg_hash(seed ^ 0xc2b2ae35u);
    const auto function_seed = sampling::pcg_hash(seed ^ 0x82a2b175u);
    const auto guide_seed = sampling::pcg_hash(seed ^ 0x9e3779b9u);
    RayOpticalDepth prefix;
    Float collision_mass = 0.f, selected_weight = 0.f;
    Float selected_distance = limit;
    Float3 selected_numerator = runes::float3{}, selected_guide = runes::float3{};
    Float emission_mass = 0.f, emission_weight = 0.f;
    Float3 emission_numerator = runes::float3{};
    Float3 analytic_emission = runes::float3{};
    Float3 terminal_guide = runes::float3{1, 1, 1}, terminal_target = runes::float3{1, 1, 1};
    Float t = 0.f;
    while_(
        [&] { return (t < limit) & (invalid == 0u); },
        [&] {
            const auto segment = walker.interval(t, limit, false);
            check_interval(t, segment.end, invalid);
            if_(invalid != 0u, [&] { break_(); });
            const auto length = segment.end - t;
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
                auto ray = prefix;
                accumulate_optical_depth(ray, segment, position - t);
                evaluation.optical_depth = &ray;
                return transmittance(volumes, origin, direction, position, random, invalid, medium, method, evaluation);
            };
            auto guide_at = [&](F position) {
                return value_at(position, settings.guide == FunctionalGuideKind::Estimator ? function_seed : guide_seed,
                                settings.guide == FunctionalGuideKind::Rrt);
            };
            if_(maximum_component(segment.heterogeneous_extinction_bound) == 0.f, [&] {
                // Extend a single replayable prefix analytically over a homogeneous
                // interval. Uniform nodes on a long tail can have no representable
                // sample in its nonzero-transmittance region.
                const auto prefix_guide = guide_at(t);
                Float3 prefix_target = prefix_guide;
                if (settings.guide == FunctionalGuideKind::Rrt) prefix_target = value_at(t, function_seed);
                const auto attenuation = attenuation_integral(segment.homogeneous_extinction, length);
                if (volumes.emissive)
                    analytic_emission += original * prefix_target * segment.homogeneous_emission * attenuation;
                ControlPolynomial control;
                control.c[0] = segment.homogeneous_extinction;
                const TransmittancePiece piece{Float{t}, segment.end, absolute_components(prefix_guide),
                                               segment.homogeneous_extinction, control};
                // Constant extinction does not imply constant scattering. Keep
                // the analytic transmittance proposal, evaluating albedo at
                // actual quadrature nodes for spatial material fields.
                if_(scatter & segment.scattering_varying & (maximum_component(segment.scattering_average) > 0.f), [&] {
                    DistanceReservoir node;
                    node.observe_scattering(piece, proposal_importance, candidate_state, invalid,
                                             [&](F position) { return walker.scattering(position); },
                                             fluence, settings.quadrature_samples);
                    if_((node.mass > 0.f) & (invalid == 0u), [&] {
                        collision_mass += node.mass;
                        if_(open_random(candidate_state) * collision_mass < node.mass, [&] {
                            selected_distance = node.distance;
                            selected_numerator = original * prefix_target *
                                                 exponential(segment.homogeneous_extinction, node.distance - t) *
                                                 node.scattering;
                            selected_guide = node.transmittance * node.scattering;
                            selected_weight = node.point_weight;
                        });
                    });
                });
                if_(scatter & !segment.scattering_varying & (maximum_component(segment.homogeneous_scattering) > 0.f), [&] {
                    DistanceReservoir node;
                    node.observe(
                        piece, proposal_importance * absolute_components(prefix_guide) * segment.homogeneous_scattering,
                        candidate_state, invalid);
                    if_((node.mass > 0.f) & (invalid == 0u), [&] {
                        const auto illumination = fluence(node.distance);
                        const auto mass = node.mass * illumination;
                        check_proposal_mass(mass, invalid);
                        collision_mass += mass;
                        if_((invalid == 0u) & (open_random(candidate_state) * collision_mass < mass), [&] {
                            selected_distance = node.distance;
                            selected_numerator = original * prefix_target *
                                                 exponential(segment.homogeneous_extinction, node.distance - t) *
                                                 segment.homogeneous_scattering;
                            selected_guide = node.transmittance * segment.homogeneous_scattering;
                            selected_weight = node.point_weight * illumination;
                        });
                    });
                });
                if (volumes.emissive)
                    if_(segment.grid_source_bound > 0.f, [&] {
                        for_(settings.quadrature_samples, [&](UInt) {
                            DistanceReservoir node;
                            node.observe(piece, proposal_importance * absolute_components(prefix_guide), emission_state,
                                         invalid);
                            if_(node.mass > 0.f, [&] {
                                const auto source = walker.grid_emission(node.distance);
                                const auto weight = component_sum(proposal_importance * node.transmittance * source);
                                const auto mass =
                                    weight * node.mass / (node.point_weight * float(settings.quadrature_samples));
                                check_proposal_mass(mass, invalid);
                                emission_mass += mass;
                                if_((invalid == 0u) & (open_random(emission_state) * emission_mass < mass), [&] {
                                    emission_numerator =
                                        original * prefix_target *
                                        exponential(segment.homogeneous_extinction, node.distance - t) * source;
                                    emission_weight = weight;
                                });
                            });
                        });
                    });
                terminal_guide = prefix_guide * exponential(segment.homogeneous_extinction, length);
                terminal_target = prefix_target * exponential(segment.homogeneous_extinction, length);
                accumulate_optical_depth(prefix, segment, length);
                t = segment.end;
                continue_();
            });
            if_(scatter & ((maximum_component(segment.scattering_average) > 0.f) |
                           (maximum_component(segment.heterogeneous_extinction_bound) > 0.f)),
                [&] {
                    for_(settings.quadrature_samples, [&](UInt) {
                        const auto position =
                            minimum(next_float_down(segment.end), t + length * open_random(candidate_state));
                        const auto sigma = walker.scattering(position);
                        const auto guide = guide_at(position);
                        Float3 target = guide;
                        if (settings.guide == FunctionalGuideKind::Rrt) target = value_at(position, function_seed);
                        const auto numerator = original * target * sigma;
                        const auto weight =
                            component_sum(proposal_importance * absolute_components(guide * sigma)) * fluence(position);
                        const auto mass = weight * length / float(settings.quadrature_samples);
                        check_proposal_mass(mass, invalid);
                        collision_mass += mass;
                        if_((invalid == 0u) & (open_random(candidate_state) * collision_mass < mass), [&] {
                            selected_distance = position;
                            selected_numerator = numerator;
                            selected_guide = absolute_components(guide * sigma);
                            selected_weight = weight;
                        });
                    });
                });
            if (volumes.emissive)
                if_((maximum_component(segment.homogeneous_emission) > 0.f) | (segment.grid_source_bound > 0.f), [&] {
                    for_(settings.quadrature_samples, [&](UInt) {
                        const auto position =
                            minimum(next_float_down(segment.end), t + length * open_random(emission_state));
                        const auto source = walker.coefficients(position).emission;
                        if (statistics) statistics->emission_queries += 1u;
                        const auto guide = guide_at(position);
                        Float3 target = guide;
                        if (settings.guide == FunctionalGuideKind::Rrt) target = value_at(position, function_seed);
                        const auto numerator = original * target * source;
                        const auto weight = component_sum(proposal_importance * absolute_components(guide * source));
                        const auto mass = weight * length / float(settings.quadrature_samples);
                        check_proposal_mass(mass, invalid);
                        emission_mass += mass;
                        if_((invalid == 0u) & (open_random(emission_state) * emission_mass < mass), [&] {
                            emission_numerator = numerator;
                            emission_weight = weight;
                        });
                    });
                });
            if_(segment.end == limit, [&] {
                terminal_guide = guide_at(limit);
                terminal_target = terminal_guide;
                if (settings.guide == FunctionalGuideKind::Rrt) terminal_target = value_at(limit, function_seed);
            });
            accumulate_optical_depth(prefix, segment, length);
            t = segment.end;
        });
    FunctionalSample result;
    const auto escape_mass = component_sum(proposal_importance * absolute_components(terminal_guide));
    const auto total = collision_mass + escape_mass;
    check_proposal_mass(escape_mass, invalid);
    check_proposal_mass(total, invalid);
    check_proposal_mass(emission_mass, invalid);
    result.emission = analytic_emission;
    if_((emission_mass > 0.f) & (invalid == 0u),
        [&] { result.emission += scale(emission_numerator, emission_mass / emission_weight); });
    beta = runes::float3{};
    if_((total > 0.f) & (invalid == 0u), [&] {
        result.escape_probability = escape_mass / total;
        if_else(
            open_random(candidate_state) * total < collision_mass,
            [&] {
                result.collision.scattered = true;
                result.collision.distance = selected_distance;
                result.joint_distance_denominator = selected_weight / total;
                beta = scale(selected_numerator, 1.f / result.joint_distance_denominator);
                result.guide_factor = selected_guide;
            },
            [&] {
                beta = scale(original * terminal_target, 1.f / result.escape_probability);
                result.guide_factor = absolute_components(terminal_guide);
            });
    });
    check_tracking_weight(beta, invalid);
    check_tracking_weight(result.emission, invalid);
    return result;
}

// Each piece contributes N quadrature nodes with within-piece density b.
// Resampling nodes with probabilities p and dividing by N*b*p preserves the sum
// of their Monte Carlo integrals; averaging the guide recovers physical T.
// RRT reuses that guide; RT/DT estimate T independently at the selected node.
// Guide state, quadrature nodes and resampling probabilities are common to all
// modes. The strict residual bound keeps guide factors positive.
template <class Fluence = UnitFluence>
FunctionalSample sample_functional(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, Float3 &beta, UInt seed,
                                   UInt &invalid, UInt medium = UInt{0u}, TransmittanceMethod method = {},
                                   Bool scatter = Bool{true}, Fluence fluence = {},
                                   V3 importance = Float3{runes::float3{1, 1, 1}},
                                   FunctionalSamplingSettings settings = {}, const TransmittanceOptions &options = {}) {
    if (!settings.guide_rate || !settings.quadrature_samples)
        throw std::invalid_argument("functional guide rate and quadrature count must be positive");
    if_(!finite3(importance) | (maximum_component(-importance) > 0.f) | !(maximum_component(importance) > 0.f),
        [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    bool has_grid = volumes.runtime && volumes.runtime->heterogeneous;
    for (const auto &region : volumes.regions) has_grid |= region.grid || region.extinction_varying;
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
    const auto original = Float3{beta};
    const auto guide_seed = sampling::pcg_hash(seed ^ 0x82a2b175u);
    UInt proposal_state = sampling::pcg_hash(seed ^ 0x7f4a7c15u), source_state = sampling::pcg_hash(seed ^ 0xc2b2ae35u);
    DistanceReservoir collision, source;
    Float3 homogeneous_emission = runes::float3{};
    const auto terminal = transmittance_function(
        walker, limit, guide_seed, invalid, TransmittanceKind::ResidualRatio, options.control,
        [&](const TransmittancePiece &piece, const Interval &segment) {
            if_(scatter & (maximum_component(segment.scattering_average) > 0.f), [&] {
                collision.observe_scattering(
                    piece, importance, proposal_state, invalid,
                    [&](F position) {
                        return walker.scattering(position);
                    },
                    fluence, settings.quadrature_samples);
            });
            if (volumes.emissive) {
                homogeneous_emission += piece.source_integral(segment.homogeneous_emission, source_state);
                if_(segment.grid_source_bound > 0.f, [&] {
                    source.observe(piece, scale(importance, segment.grid_source_bound) * piece.prefix, source_state,
                                   invalid);
                });
            }
        },
        float(settings.guide_rate));
    FunctionalSample result;
    const auto escape = component_sum(importance * terminal);
    const auto total = collision.mass + escape;
    if_(!isfinite(total) | !isfinite(escape) | !isfinite(source.mass) | (escape < 0.f) | (collision.mass < 0.f) |
            (source.mass < 0.f),
        [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    Float selected_distance = limit;
    Float3 selected_tr = terminal, source_tr = source.transmittance;
    if_((total > 0.f) & (invalid == 0u), [&] {
        result.escape_probability = escape / total;
        if_(open_random(proposal_state) * total < collision.mass, [&] {
            result.collision.scattered = true;
            result.collision.distance = collision.distance;
            selected_distance = collision.distance;
            selected_tr = collision.transmittance;
            result.joint_distance_denominator = collision.point_weight / total;
        });
    });
    // The separate spectral guide state follows the common RRT realization,
    // not the mode-dependent throughput. Scalar PDFs cancel when this state
    // is normalized before constructing the next distance proposal.
    const Float3 guide_tr = selected_tr;
    if (estimator != TransmittanceKind::ResidualRatio) {
        const auto values = evaluate_function(walker, volumes.emissive ? limit : F{selected_distance},
                                              sampling::pcg_hash(seed ^ 0x9e3779b9u), invalid, estimator,
                                              selected_distance, source.distance);
        selected_tr = values.first;
        source_tr = values.second;
        homogeneous_emission = values.homogeneous_emission;
    }
    if (volumes.emissive) {
        result.emission = original * homogeneous_emission;
        if_(source.mass > 0.f, [&] {
            result.emission +=
                scale(original * source_tr * walker.grid_emission(source.distance), source.mass / source.point_weight);
        });
    }
    if_else(
        result.collision.scattered,
        [&] {
            if_(!(result.joint_distance_denominator > 0.f) | !isfinite(result.joint_distance_denominator),
                [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
            beta = scale(original * selected_tr * collision.scattering, 1.f / result.joint_distance_denominator);
            result.guide_factor = guide_tr * collision.scattering;
        },
        [&] {
            result.guide_factor = guide_tr;
            beta = runes::float3{};
            if_(result.escape_probability > 0.f,
                [&] { beta = scale(original * selected_tr, 1.f / result.escape_probability); });
        });
    check_tracking_weight(beta, invalid);
    check_tracking_weight(result.emission, invalid);
    return result;
}
// Keep conditional quadrature metadata with the functional sampler, while
// exposing the same transport/source contract to the integrator.
struct FunctionalSegmentSample {
    MediumSegmentResult segment;
    Float3 guide_factor = runes::float3{1, 1, 1};
};
template <class Fluence>
FunctionalSegmentSample
sample_functional_segment(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, V3 incident, UInt seed,
                          UInt &invalid, UInt medium, TransmittanceMethod method, Bool scatter, Fluence &&fluence,
                          V3 importance, FunctionalSamplingSettings settings, const TransmittanceOptions &options) {
    Float3 beta = incident;
    const auto sample = sample_functional(volumes, origin, direction, limit, beta, seed, invalid, medium, method,
                                          scatter, std::forward<Fluence>(fluence), importance, settings, options);
    FunctionalSegmentSample result;
    result.segment.continuation = medium_continuation(sample.collision, beta);
    result.segment.source_radiance = sample.emission;
    result.guide_factor = sample.guide_factor;
    return result;
}
} // namespace sowilo::gpu::volume
