#pragma once
#include "volume/segment_result.hpp"
#include "volume/medium_ray_query.hpp"

namespace sowilo::gpu::volume {
inline Float natural_log(F value) { return log2(value) * std::numbers::ln2_v<float>; }
inline Float3 coefficient_ratio(V3 value, F rate) {
    return make_float3(extract<0>(value) / rate, extract<1>(value) / rate, extract<2>(value) / rate);
}
// These densities live in different measures. In particular a reduced
// null-path density is never exposed as a marginal scattering-distance PDF.
struct DistanceDensity {
    Float value = 0.f;
    Float log_value = 0.f;
    Bool supported = false;
};
struct DiscreteProbability {
    Float value = 1.f;
};
struct NullPathLikelihood {
    Float log_null = 0.f;
    Bool supported = true;
    void null_event(F probability) {
        if_else(probability > 0.f, [&] { log_null += natural_log(probability); }, [&] { supported = false; });
    }
};
enum class DirectDistanceTechnique { Mis, Distance, Equiangular };

struct EquiangularProposal {
    Bool valid = false;
    Float begin = 0.f, end = 0.f, projection = 0.f, height = 0.f;
    Float angle_begin = 0.f, angle_extent = 0.f;
    EquiangularProposal(const MediumRayQuery &query, V3 anchor) {
        const auto support = query.scattering_support();
        begin = support.begin;
        end = support.end;
        const auto delta = anchor - query.origin();
        projection = dot3(delta, query.direction());
        const auto perpendicular = delta - scale(query.direction(), projection);
        const auto h2 = dot3(perpendicular, perpendicular);
        if_(support.valid & isfinite(begin) & isfinite(end) & (end > begin) & isfinite(projection) & (h2 > 0.f) &
                isfinite(h2),
            [&] {
                height = sqrt(h2);
                angle_begin = atan2(begin - projection, height);
                const auto norm = maximum(height, maximum(absolute(begin - projection), absolute(end - projection)));
                const auto h = height / norm, a = (begin - projection) / norm, b = (end - projection) / norm;
                angle_extent = atan2(h * ((end - begin) / norm), h * h + a * b);
                valid = (angle_extent > 0.f) & isfinite(angle_extent) & isfinite(angle_begin);
            });
    }
    DistanceDensity density(F t) const {
        DistanceDensity result;
        if_(valid & isfinite(t) & (t >= begin) & (t < end), [&] {
            const auto delta = t - projection;
            const auto norm = maximum(absolute(delta), height);
            const auto a = delta / norm, b = height / norm;
            result.log_value =
                natural_log(height) - natural_log(angle_extent) - 2.f * natural_log(norm) - natural_log(a * a + b * b);
            result.value = exp(result.log_value);
            result.supported = isfinite(result.log_value);
        });
        return result;
    }
    Float sample(F u) const {
        Float t = begin;
        if_(valid, [&] {
            if_else((projection >= begin) & (projection <= end),
                    [&] {
                        // Around the closest point, retaining the local light offset
                        // avoids subtracting two widely separated segment endpoints.
                        const auto angle = angle_begin + u * angle_extent;
                        t = projection + height * sin(angle) / cos(angle);
                    },
                    [&] {
                        // Outside the interval, inverse atan in absolute angles can
                        // round every sample to the same angle. Invert relative to
                        // begin instead, using positive sine-interpolation weights:
                        // (t-begin)/(end-begin) = sin(u*theta)*r0 /
                        //   (sin((1-u)*theta)*r1 + sin(u*theta)*r0).
                        // Scaled radii and sinc keep even tiny angular spans resolved.
                        const auto z0 = begin - projection, z1 = end - projection;
                        const auto m0 = maximum(height, absolute(z0)), m1 = maximum(height, absolute(z1));
                        const auto m = maximum(m0, m1);
                        const auto x0 = z0 / m0, h0 = height / m0, x1 = z1 / m1, h1 = height / m1;
                        const auto r0 = (m0 / m) * sqrt(x0 * x0 + h0 * h0);
                        const auto r1 = (m1 / m) * sqrt(x1 * x1 + h1 * h1);
                        auto sinc = [](F x) {
                            Float result = 1.f;
                            if_else(absolute(x) < .01f, [&] {
                                const auto squared = x * x;
                                result = 1.f - squared * (1.f / 6.f - squared / 120.f);
                            }, [&] { result = sin(x) / x; });
                            return result;
                        };
                        const auto a = (1.f - u) * sinc((1.f - u) * angle_extent) * r1;
                        const auto b = u * sinc(u * angle_extent) * r0;
                        t = begin + (end - begin) * (b / (a + b));
                    });
            t = clamp(t, -ray_max, ray_max);
            t = maximum(begin, minimum(t, next_float_down(end)));
        });
        return t;
    }
};

// A scaled RGB carrier represents the forced-null transport without dividing by
// Pnull. It also provides the scale-free hypothetical continuation for ps.
struct ScaledRgbCarrier {
    Float3 direction = runes::float3{};
    Float log_scale = 0.f;
    Bool nonzero = false;
    explicit ScaledRgbCarrier(V3 value) {
        const auto norm = absolute_max_component(value);
        if_(norm > 0.f, [&] {
            direction = make_float3(extract<0>(value) / norm, extract<1>(value) / norm, extract<2>(value) / norm);
            log_scale = natural_log(norm);
            nonzero = true;
        });
    }
    void multiply(V3 factor) {
        if_(nonzero, [&] {
            const auto value = direction * factor;
            const auto norm = absolute_max_component(value);
            if_else(
                norm > 0.f,
                [&] {
                    direction =
                        make_float3(extract<0>(value) / norm, extract<1>(value) / norm, extract<2>(value) / norm);
                    log_scale += natural_log(norm);
                },
                [&] {
                    // All component products may underflow before the shared
                    // logarithmic scale restores them. Recover that rare case in
                    // log space; the ordinary null-event path stays inexpensive.
                    std::array<Float, 3> logarithms{Float{0.f}, Float{0.f}, Float{0.f}};
                    std::array<Bool, 3> active{Bool{false}, Bool{false}, Bool{false}};
                    Bool any = false;
                    Float largest = 0.f;
                    for (unsigned i = 0; i < 3; ++i) {
                        const auto a = component(direction, i), b = component(factor, i);
                        active[i] = (absolute(a) > 0.f) & (absolute(b) > 0.f);
                        if_(active[i], [&] {
                            logarithms[i] = natural_log(absolute(a)) + natural_log(absolute(b));
                            if_else(
                                any, [&] { largest = maximum(largest, logarithms[i]); },
                                [&] { largest = logarithms[i]; });
                            any = true;
                        });
                    }
                    std::array<Float, 3> restored{Float{0.f}, Float{0.f}, Float{0.f}};
                    if_(any, [&] {
                        for (unsigned i = 0; i < 3; ++i)
                            if_(active[i], [&] {
                                restored[i] = exp(logarithms[i] - largest);
                                if_((component(direction, i) < 0.f) != (component(factor, i) < 0.f),
                                    [&] { restored[i] = -restored[i]; });
                            });
                        log_scale += largest;
                    });
                    direction = make_float3(restored[0], restored[1], restored[2]);
                    nonzero = any;
                });
        });
    }
    void attenuate(V3 extinction, F length) {
        if_(nonzero, [&] {
            std::array<Float, 3> a{Float{-ray_max}, Float{-ray_max}, Float{-ray_max}};
            for (unsigned i = 0; i < 3; ++i) {
                const auto v = component(direction, i);
                if_(absolute(v) > 0.f, [&] { a[i] = natural_log(absolute(v)) - component(extinction, i) * length; });
            }
            const auto m = maximum(a[0], maximum(a[1], a[2]));
            std::array<Float, 3> v{Float{0.f}, Float{0.f}, Float{0.f}};
            if_(isfinite(m), [&] {
                for (unsigned i = 0; i < 3; ++i)
                    if_(component(direction, i) != 0.f, [&] {
                        v[i] = exp(a[i] - m);
                        if_(component(direction, i) < 0.f, [&] { v[i] = -v[i]; });
                    });
            });
            direction = make_float3(v[0], v[1], v[2]);
            log_scale += m;
            nonzero = absolute_max_component(direction) > 0.f;
        });
    }
    Float3 weighted(V3 factor, F logarithmic_factor) const {
        std::array<Float, 3> result{Float{0.f}, Float{0.f}, Float{0.f}};
        if_(nonzero, [&] {
            for (unsigned i = 0; i < 3; ++i) {
                const auto a = component(direction, i), b = component(factor, i);
                if_((absolute(a) > 0.f) & (absolute(b) > 0.f), [&] {
                    // Multiplying before taking logs can underflow even when
                    // the final, rescaled contribution is representable.
                    result[i] =
                        exp(log_scale + natural_log(absolute(a)) + natural_log(absolute(b)) + logarithmic_factor);
                    if_((a < 0.f) != (b < 0.f), [&] { result[i] = -result[i]; });
                });
            }
        });
        return make_float3(result[0], result[1], result[2]);
    }

  private:
    static Float component(V3 value, unsigned i) {
        if (i == 0) return Float{extract<0>(value)};
        if (i == 1) return Float{extract<1>(value)};
        return Float{extract<2>(value)};
    }
};
inline Float null_scatter_probability(V3 carrier, const Coefficients &c, F rate, UInt &invalid) {
    Float result = 0.f;
    if_(!finite3(carrier) | !finite3(c.scattering) | !finite3(c.extinction) | !isfinite(rate) | !(rate > 0.f),
        [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    if_(invalid == 0u, [&] {
        // The common rate cancels. Divide before multiplying the carrier so
        // dilute media do not flush both weighted coefficients to zero.
        const auto s = absolute_max_component(carrier * coefficient_ratio(c.scattering, rate));
        const auto n = absolute_max_component(carrier * coefficient_ratio(splat(rate) - c.extinction, rate));
        const auto norm = maximum(s, n);
        if_(norm > 0.f, [&] { result = (s / norm) / (s / norm + n / norm); });
    });
    const auto null_probability = 1.f - result;
    if_(!isfinite(result) | !isfinite(null_probability) | (result < 0.f) | (result > 1.f) | (null_probability < 0.f) |
            (null_probability > 1.f),
        [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    return result;
}
inline Float distance_mis_weight(const NullPathLikelihood &likelihood, F rate, F ps, const DistanceDensity &equi,
                                 const DiscreteProbability &alpha_distance, bool distance = true) {
    Float result = distance ? 0.f : 1.f;
    if_else(
        alpha_distance.value == 1.f, [&] { result = distance ? 1.f : 0.f; },
        [&] {
            if_(likelihood.supported & (ps > 0.f) & (rate > 0.f), [&] {
                if_else(
                    equi.supported,
                    [&] {
                        const auto a = likelihood.log_null + natural_log(rate) + natural_log(ps) +
                                       natural_log(alpha_distance.value);
                        const auto b = equi.log_value + natural_log(1.f - alpha_distance.value);
                        if_else(
                            a >= b,
                            [&] {
                                const auto ratio = exp(2.f * (b - a));
                                result = (distance ? Float{1.f} : Float{ratio}) / (1.f + ratio);
                            },
                            [&] {
                                const auto ratio = exp(2.f * (a - b));
                                result = (distance ? Float{ratio} : Float{1.f}) / (1.f + ratio);
                            });
                    },
                    [&] { result = distance ? 1.f : 0.f; });
            });
        });
    return result;
}
class NullEventStream {
    MediumTraversalCursor &cursor_;
    UInt state_;

  public:
    Float position = 0.f;
    NullEventStream(MediumTraversalCursor &cursor, U seed) : cursor_(cursor), state_(seed) {}
    Interval interval(F limit) { return cursor_.interval(position, limit, false); }
    Float next(F rate) { return next_candidate(position, rate, state_); }
    Coefficients coefficients(F t) { return cursor_.coefficients(t); }
};

inline MediumSegmentResult sample_direct_segment(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                                 V3 incident, UInt seed, UInt &invalid, UInt medium, V3 anchor,
                                                 Bool finite_endpoint, Bool allow_direct,
                                                 TrackingStatistics *statistics = nullptr,
                                                 DirectDistanceTechnique technique = DirectDistanceTechnique::Mis) {
    MediumSegmentResult result;
    // Rates and equiangular densities use world-distance units, as in path
    // traversal. Straight shadow consumers normalize their direction separately.
    if_(!finite3(direction) | (absolute(dot3(direction, direction) - 1.f) > .0002f),
        [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    if_(!finite3(origin) | !isfinite(limit) | (limit < 0.f),
        [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    check_tracking_weight(incident, invalid);
    Float3 beta = incident;
    MediumRayQuery query(volumes, origin, direction, limit, medium, volumes.emissive);
    MediumTraversalCursor cursor(query, statistics, false);
    NullEventStream stream(cursor, sampling::pcg_hash(seed ^ 0x6a09e667u));
    UInt event_state = sampling::pcg_hash(seed ^ 0xbb67ae85u);
    UInt direct_state = sampling::pcg_hash(seed ^ 0x3c6ef372u);
    EquiangularProposal equi(query, anchor);
    DiscreteProbability alpha;
    Bool equi_selected = false;
    if_(allow_direct & finite_endpoint & equi.valid, [&] {
        if (technique == DirectDistanceTechnique::Mis) {
            alpha.value = .5f;
            equi_selected = random(direct_state) >= .5f;
        } else if (technique == DirectDistanceTechnique::Equiangular) {
            alpha.value = 0.f;
            equi_selected = true;
        }
    });
    if (statistics) if_(allow_direct & finite_endpoint, [&] { statistics->direct_attempts += 1u; });
    const auto te = equi.sample(open_random(direct_state));
    Bool continuation_active = absolute_max_component(beta) > 0.f;
    Bool direct_pending = allow_direct & finite_endpoint & equi_selected;
    ScaledRgbCarrier carrier(incident);
    NullPathLikelihood likelihood;
    auto equi_snapshot = [&](const Interval &interval) {
        const auto c = stream.coefficients(te);
        check_majorant(c, interval.extinction_majorant, invalid);
        const auto q = equi.density(te);
        if_(carrier.nonzero & (maximum_component(c.scattering) > 0.f) & q.supported, [&] {
            Float weight = 1.f;
            if (technique == DirectDistanceTechnique::Mis)
                weight = distance_mis_weight(
                    likelihood, interval.candidate_rate,
                    null_scatter_probability(carrier.direction, c, interval.candidate_rate, invalid), q, alpha, false);
            if_(weight > 0.f, [&] {
                result.direct_sample.valid = true;
                result.direct_sample.distance = te;
                result.direct_sample.scattering_weight =
                    carrier.weighted(c.scattering, natural_log(weight) - q.log_value - natural_log(1.f - alpha.value));
            });
        });
        direct_pending = false;
    };
    while_(
        [&] { return (stream.position < limit) & (invalid == 0u) & (continuation_active | direct_pending); },
        [&] {
            const auto interval = stream.interval(limit);
            check_interval(stream.position, interval.end, invalid);
            check_tracking_rate(interval.candidate_rate, invalid);
            if_(invalid != 0u, [&] { break_(); });
            if_(!interval.heterogeneous & (maximum_component(interval.homogeneous_scattering) == 0.f), [&] {
                if_(direct_pending & (te < interval.end), [&] { direct_pending = false; });
                const auto length = interval.end - stream.position;
                if_(continuation_active, [&] {
                    if (volumes.emissive)
                        result.source_radiance += beta * interval.homogeneous_emission *
                                                  attenuation_integral(interval.homogeneous_extinction, length);
                    beta *= exponential(interval.homogeneous_extinction, length);
                    continuation_active = absolute_max_component(beta) > 0.f;
                });
                carrier.attenuate(interval.homogeneous_extinction, length);
                stream.position = interval.end;
                continue_();
            });
            if_(interval.candidate_rate == 0.f, [&] {
                if_(direct_pending & (te < interval.end), [&] { direct_pending = false; });
                if (volumes.emissive)
                    if_(continuation_active, [&] {
                        result.source_radiance +=
                            scale(beta * interval.homogeneous_emission, interval.end - stream.position);
                    });
                stream.position = interval.end;
                continue_();
            });
            while_(
                [&] {
                    return (stream.position < interval.end) & (invalid == 0u) & (continuation_active | direct_pending);
                },
                [&] {
                    const auto candidate = stream.next(interval.candidate_rate);
                    if_(direct_pending & (te < interval.end) & (te <= candidate), [&] { equi_snapshot(interval); });
                    if_(candidate >= interval.end, [&] {
                        stream.position = interval.end;
                        break_();
                    });
                    if_(!continuation_active & !direct_pending, [&] { break_(); });
                    stream.position = candidate;
                    if (statistics) statistics->direct_tracking_events += 1u;
                    const auto c = stream.coefficients(candidate);
                    check_majorant(c, interval.extinction_majorant, invalid);
                    if_(invalid != 0u, [&] { break_(); });
                    const auto null = splat(interval.candidate_rate) - c.extinction;
                    const auto ps = null_scatter_probability(carrier.direction, c, interval.candidate_rate, invalid);
                    const auto pn = 1.f - ps;
                    if_(invalid != 0u, [&] { break_(); });
                    if_(continuation_active, [&] {
                        if (volumes.emissive)
                            result.source_radiance += beta * coefficient_ratio(c.emission, interval.candidate_rate);
                        if_else(
                            random(event_state) < ps,
                            [&] {
                                beta *= coefficient_ratio(coefficient_ratio(c.scattering, interval.candidate_rate), ps);
                                result.continuation.collision.scattered = true;
                                result.continuation.collision.distance = candidate;
                                continuation_active = false;
                                if_(allow_direct & finite_endpoint & !equi_selected, [&] {
                                    const auto weight = distance_mis_weight(likelihood, interval.candidate_rate, ps,
                                                                            equi.density(candidate), alpha);
                                    result.direct_sample.valid = weight > 0.f;
                                    result.direct_sample.distance = candidate;
                                    result.direct_sample.scattering_weight = scale(beta, weight / alpha.value);
                                });
                            },
                            [&] {
                                if_else(
                                    pn > 0.f,
                                    [&] {
                                        beta *= coefficient_ratio(coefficient_ratio(null, interval.candidate_rate), pn);
                                    },
                                    [&] { beta = runes::float3{}; });
                                continuation_active = absolute_max_component(beta) > 0.f;
                            });
                        check_tracking_weight(beta, invalid);
                    });
                    carrier.multiply(coefficient_ratio(null, interval.candidate_rate));
                    likelihood.null_event(pn);
                    if_(!carrier.nonzero, [&] { direct_pending = false; });
                });
        });
    result.continuation = medium_continuation(result.continuation.collision, beta);
    check_tracking_weight(result.source_radiance, invalid);
    check_tracking_weight(result.direct_sample.scattering_weight, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
