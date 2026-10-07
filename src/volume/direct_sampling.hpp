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
    Var<float> value = 0.f;
    Var<float> log_value = 0.f;
    Var<bool> supported = false;
};
struct DiscreteProbability {
    Var<float> value = 1.f;
};
struct NullPathLikelihood {
    Var<float> log_null = 0.f;
    Var<bool> supported = true;
    void null_event(F probability) {
        if_else(
            probability > 0.f, [&] { log_null.store(log_null.load() + (natural_log(probability))); },
            [&] { supported.store(false); });
    }
};
enum class DirectDistanceTechnique { Mis, Distance, Equiangular };

struct EquiangularProposal {
    Var<bool> valid = false;
    Var<float> begin = 0.f, end = 0.f, projection = 0.f, height = 0.f;
    Var<float> angle_begin = 0.f, angle_extent = 0.f;
    template <class Query> EquiangularProposal(const Query &query, V3 anchor) {
        const auto support = query.scattering_support();
        begin.store(support.begin.load());
        end.store(support.end.load());
        const auto delta = anchor - query.origin();
        projection.store(dot3(delta, query.direction()));
        const auto perpendicular = delta - scale(query.direction(), projection.load());
        const auto h2 = dot3(perpendicular, perpendicular);
        if_(support.valid.load() & isfinite(begin.load()) & isfinite(end.load()) & (end.load() > begin.load()) &
                isfinite(projection.load()) & (h2 > 0.f) & isfinite(h2),
            [&] {
                height.store(sqrt(h2));
                angle_begin.store(atan2(begin.load() - projection.load(), height.load()));
                const auto norm = maximum(height.load(), maximum(absolute(begin.load() - projection.load()),
                                                                 absolute(end.load() - projection.load())));
                const auto h = height.load() / norm, a = (begin.load() - projection.load()) / norm,
                           b = (end.load() - projection.load()) / norm;
                angle_extent.store(atan2(h * ((end.load() - begin.load()) / norm), h * h + a * b));
                valid.store((angle_extent.load() > 0.f) & isfinite(angle_extent.load()) & isfinite(angle_begin.load()));
            });
    }
    DistanceDensity density(F t) const {
        DistanceDensity result;
        if_(valid.load() & isfinite(t) & (t >= begin.load()) & (t < end.load()), [&] {
            const auto delta = t - projection.load();
            const auto norm = maximum(absolute(delta), height.load());
            const auto a = delta / norm, b = height.load() / norm;
            result.log_value.store(natural_log(height.load()) - natural_log(angle_extent.load()) -
                                   2.f * natural_log(norm) - natural_log(a * a + b * b));
            result.value.store(exp(result.log_value.load()));
            result.supported.store(isfinite(result.log_value.load()));
        });
        return result;
    }
    Float sample(F u) const {
        Var<float> t = begin.load();
        if_(valid.load(), [&] {
            if_else((projection.load() >= begin.load()) & (projection.load() <= end.load()),
                    [&] {
                        // Around the closest point, retaining the local light offset
                        // avoids subtracting two widely separated segment endpoints.
                        const auto angle = angle_begin.load() + u * angle_extent.load();
                        t.store(projection.load() + height.load() * sin(angle) / cos(angle));
                    },
                    [&] {
                        // Outside the interval, inverse atan in absolute angles can
                        // round every sample to the same angle. Invert relative to
                        // begin instead, using positive sine-interpolation weights:
                        // (t-begin)/(end-begin) = sin(u*theta)*r0 /
                        //   (sin((1-u)*theta)*r1 + sin(u*theta)*r0).
                        // Scaled radii and sinc keep even tiny angular spans resolved.
                        const auto z0 = begin.load() - projection.load(), z1 = end.load() - projection.load();
                        const auto m0 = maximum(height.load(), absolute(z0)), m1 = maximum(height.load(), absolute(z1));
                        const auto m = maximum(m0, m1);
                        const auto x0 = z0 / m0, h0 = height.load() / m0, x1 = z1 / m1, h1 = height.load() / m1;
                        const auto r0 = (m0 / m) * sqrt(x0 * x0 + h0 * h0);
                        const auto r1 = (m1 / m) * sqrt(x1 * x1 + h1 * h1);
                        auto sinc = [](F x) {
                            Var<float> result = 1.f;
                            if_else(
                                absolute(x) < .01f,
                                [&] {
                                    const auto squared = x * x;
                                    result.store(1.f - squared * (1.f / 6.f - squared / 120.f));
                                },
                                [&] { result.store(sin(x) / x); });
                            return result.load();
                        };
                        const auto a = (1.f - u) * sinc((1.f - u) * angle_extent.load()) * r1;
                        const auto b = u * sinc(u * angle_extent.load()) * r0;
                        t.store(begin.load() + (end.load() - begin.load()) * (b / (a + b)));
                    });
            t.store(clamp(t.load(), -ray_max, ray_max));
            t.store(maximum(begin.load(), minimum(t.load(), next_float_down(end.load()))));
        });
        return t.load();
    }
};

// A scaled RGB carrier represents the forced-null transport without dividing by
// Pnull. It also provides the scale-free hypothetical continuation for ps.
struct ScaledRgbCarrier {
    Var<runes::float3> direction = runes::float3{};
    Var<float> log_scale = 0.f;
    Var<bool> nonzero = false;
    explicit ScaledRgbCarrier(V3 value) {
        const auto norm = absolute_max_component(value);
        if_(norm > 0.f, [&] {
            direction.store(make_float3(extract<0>(value) / norm, extract<1>(value) / norm, extract<2>(value) / norm));
            log_scale.store(natural_log(norm));
            nonzero.store(true);
        });
    }
    void multiply(V3 factor) {
        if_(nonzero.load(), [&] {
            const auto value = direction.load() * factor;
            const auto norm = absolute_max_component(value);
            if_else(
                norm > 0.f,
                [&] {
                    direction.store(
                        make_float3(extract<0>(value) / norm, extract<1>(value) / norm, extract<2>(value) / norm));
                    log_scale.store(log_scale.load() + (natural_log(norm)));
                },
                [&] {
                    // All component products may underflow before the shared
                    // logarithmic scale restores them. Recover that rare case in
                    // log space; the ordinary null-event path stays inexpensive.
                    std::array<Var<float>, 3> logarithms{Float{0.f}, Float{0.f}, Float{0.f}};
                    std::array<Var<bool>, 3> active{Bool{false}, Bool{false}, Bool{false}};
                    Var<bool> any = false;
                    Var<float> largest = 0.f;
                    for (unsigned i = 0; i < 3; ++i) {
                        const auto a = component(direction.load(), i), b = component(factor, i);
                        active[i].store((absolute(a) > 0.f) & (absolute(b) > 0.f));
                        if_(active[i].load(), [&] {
                            logarithms[i].store(natural_log(absolute(a)) + natural_log(absolute(b)));
                            if_else(
                                any.load(), [&] { largest.store(maximum(largest.load(), logarithms[i].load())); },
                                [&] { largest.store(logarithms[i].load()); });
                            any.store(true);
                        });
                    }
                    std::array<Var<float>, 3> restored{Float{0.f}, Float{0.f}, Float{0.f}};
                    if_(any.load(), [&] {
                        for (unsigned i = 0; i < 3; ++i)
                            if_(active[i].load(), [&] {
                                restored[i].store(exp(logarithms[i].load() - largest.load()));
                                if_((component(direction.load(), i) < 0.f) != (component(factor, i) < 0.f),
                                    [&] { restored[i].store(-restored[i].load()); });
                            });
                        log_scale.store(log_scale.load() + (largest.load()));
                    });
                    direction.store(make_float3(restored[0].load(), restored[1].load(), restored[2].load()));
                    nonzero.store(any.load());
                });
        });
    }
    void attenuate(V3 extinction, F length) {
        if_(nonzero.load(), [&] {
            std::array<Var<float>, 3> a{Float{-ray_max}, Float{-ray_max}, Float{-ray_max}};
            for (unsigned i = 0; i < 3; ++i) {
                const auto v = component(direction.load(), i);
                if_(absolute(v) > 0.f,
                    [&] { a[i].store(natural_log(absolute(v)) - component(extinction, i) * length); });
            }
            const auto m = maximum(a[0].load(), maximum(a[1].load(), a[2].load()));
            std::array<Var<float>, 3> v{Float{0.f}, Float{0.f}, Float{0.f}};
            if_(isfinite(m), [&] {
                for (unsigned i = 0; i < 3; ++i)
                    if_(component(direction.load(), i) != 0.f, [&] {
                        v[i].store(exp(a[i].load() - m));
                        if_(component(direction.load(), i) < 0.f, [&] { v[i].store(-v[i].load()); });
                    });
            });
            direction.store(make_float3(v[0].load(), v[1].load(), v[2].load()));
            log_scale.store(log_scale.load() + (m));
            nonzero.store(absolute_max_component(direction.load()) > 0.f);
        });
    }
    Float3 weighted(V3 factor, F logarithmic_factor) const {
        std::array<Var<float>, 3> result{Float{0.f}, Float{0.f}, Float{0.f}};
        if_(nonzero.load(), [&] {
            for (unsigned i = 0; i < 3; ++i) {
                const auto a = component(direction.load(), i), b = component(factor, i);
                if_((absolute(a) > 0.f) & (absolute(b) > 0.f), [&] {
                    // Multiplying before taking logs can underflow even when
                    // the final, rescaled contribution is representable.
                    result[i].store(exp(log_scale.load() + natural_log(absolute(a)) + natural_log(absolute(b)) +
                                        logarithmic_factor));
                    if_((a < 0.f) != (b < 0.f), [&] { result[i].store(-result[i].load()); });
                });
            }
        });
        return make_float3(result[0].load(), result[1].load(), result[2].load());
    }

  private:
    static Float component(V3 value, unsigned i) {
        if (i == 0) return Float{extract<0>(value)};
        if (i == 1) return Float{extract<1>(value)};
        return Float{extract<2>(value)};
    }
};
inline Float null_scatter_probability(V3 carrier, const Coefficients &c, F rate, Var<std::uint32_t> &invalid) {
    Var<float> result = 0.f;
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                !finite3(carrier) | !finite3(c.scattering.load()) | !finite3(c.extinction.load()) |
                                    !isfinite(rate) | !(rate > 0.f));
    if_(invalid.load() == 0u, [&] {
        // The common rate cancels. Divide before multiplying the carrier so
        // dilute media do not flush both weighted coefficients to zero.
        const auto s = absolute_max_component(carrier * coefficient_ratio(c.scattering.load(), rate));
        const auto n = absolute_max_component(carrier * coefficient_ratio(splat(rate) - c.extinction.load(), rate));
        const auto norm = maximum(s, n);
        if_(norm > 0.f, [&] { result.store((s / norm) / (s / norm + n / norm)); });
    });
    const auto null_probability = 1.f - result.load();
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                !isfinite(result.load()) | !isfinite(null_probability) | (result.load() < 0.f) |
                                    (result.load() > 1.f) | (null_probability < 0.f) | (null_probability > 1.f));
    return result.load();
}
inline Float distance_mis_weight(const NullPathLikelihood &likelihood, F rate, F ps, const DistanceDensity &equi,
                                 const DiscreteProbability &alpha_distance, bool distance = true) {
    Var<float> result = distance ? 0.f : 1.f;
    if_else(
        alpha_distance.value.load() == 1.f, [&] { result.store(distance ? 1.f : 0.f); },
        [&] {
            if_(likelihood.supported.load() & (ps > 0.f) & (rate > 0.f), [&] {
                if_else(
                    equi.supported.load(),
                    [&] {
                        const auto a = likelihood.log_null.load() + natural_log(rate) + natural_log(ps) +
                                       natural_log(alpha_distance.value.load());
                        const auto b = equi.log_value.load() + natural_log(1.f - alpha_distance.value.load());
                        if_else(
                            a >= b,
                            [&] {
                                const auto ratio = exp(2.f * (b - a));
                                result.store((distance ? Float{1.f} : Float{ratio}) / (1.f + ratio));
                            },
                            [&] {
                                const auto ratio = exp(2.f * (a - b));
                                result.store((distance ? Float{ratio} : Float{1.f}) / (1.f + ratio));
                            });
                    },
                    [&] { result.store(distance ? 1.f : 0.f); });
            });
        });
    return result.load();
}
class NullEventStream {
    MediumTraversalCursor &cursor_;
    Var<std::uint32_t> state_;

  public:
    Var<float> position = 0.f;
    NullEventStream(MediumTraversalCursor &cursor, U seed) : cursor_(cursor), state_(seed) {}
    Interval interval(F limit) { return cursor_.interval(position.load(), limit, false); }
    Float next(F rate) { return next_candidate(position.load(), rate, state_); }
    Coefficients coefficients(F t) { return cursor_.coefficients(t); }
};

inline MediumSegmentResult sample_direct_segment(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                                                 V3 incident, UInt seed, Var<std::uint32_t> &invalid, UInt medium,
                                                 V3 anchor, Bool finite_endpoint, Bool allow_direct,
                                                 TrackingStatistics *statistics = nullptr,
                                                 DirectDistanceTechnique technique = DirectDistanceTechnique::Mis) {
    MediumSegmentResult result;
    // Rates and equiangular densities use world-distance units, as in path
    // traversal. Straight shadow consumers normalize their direction separately.
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                !finite3(direction) | (absolute(dot3(direction, direction) - 1.f) > .0002f));
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                !finite3(origin) | !isfinite(limit) | (limit < 0.f));
    check_tracking_weight(incident, invalid);
    Var<runes::float3> beta = incident;
    MediumRayQuery query(volumes, origin, direction, limit, medium, volumes.emissive);
    MediumTraversalCursor cursor(query, statistics, false);
    NullEventStream stream(cursor, sampling::pcg_hash(seed ^ 0x6a09e667u));
    Var<std::uint32_t> event_state = sampling::pcg_hash(seed ^ 0xbb67ae85u);
    Var<std::uint32_t> direct_state = sampling::pcg_hash(seed ^ 0x3c6ef372u);
    EquiangularProposal equi(query, anchor);
    DiscreteProbability alpha;
    Var<bool> equi_selected = false;
    if_(allow_direct & finite_endpoint & equi.valid.load(), [&] {
        if (technique == DirectDistanceTechnique::Mis) {
            alpha.value.store(.5f);
            equi_selected.store(random(direct_state) >= .5f);
        } else if (technique == DirectDistanceTechnique::Equiangular) {
            alpha.value.store(0.f);
            equi_selected.store(true);
        }
    });
    if (statistics)
        if_(allow_direct & finite_endpoint,
            [&] { statistics->direct_attempts.store(statistics->direct_attempts.load() + (1u)); });
    const auto te = equi.sample(open_random(direct_state));
    Var<bool> continuation_active = absolute_max_component(beta.load()) > 0.f;
    Var<bool> direct_pending = allow_direct & finite_endpoint & equi_selected.load();
    ScaledRgbCarrier carrier(incident);
    NullPathLikelihood likelihood;
    auto equi_snapshot = [&](const Interval &interval) {
        const auto c = stream.coefficients(te);
        check_majorant(c, interval.extinction_majorant.load(), invalid);
        const auto q = equi.density(te);
        if_(carrier.nonzero.load() & (maximum_component(c.scattering.load()) > 0.f) & q.supported.load(), [&] {
            Var<float> weight = 1.f;
            if (technique == DirectDistanceTechnique::Mis)
                weight.store(distance_mis_weight(
                    likelihood, interval.candidate_rate.load(),
                    null_scatter_probability(carrier.direction.load(), c, interval.candidate_rate.load(), invalid), q,
                    alpha, false));
            if_(weight.load() > 0.f, [&] {
                result.direct_sample.valid.store(true);
                result.direct_sample.distance.store(te);
                result.direct_sample.scattering_weight.store(
                    carrier.weighted(c.scattering.load(), natural_log(weight.load()) - q.log_value.load() -
                                                              natural_log(1.f - alpha.value.load())));
            });
        });
        direct_pending.store(false);
    };
    while_(
        [&] {
            return (stream.position.load() < limit) & (invalid.load() == 0u) &
                   (continuation_active.load() | direct_pending.load());
        },
        [&] {
            const auto interval = stream.interval(limit);
            check_interval(stream.position.load(), interval.end.load(), invalid);
            check_tracking_rate(interval.candidate_rate.load(), invalid);
            if_(invalid.load() != 0u, [&] { break_(); });
            if_(!interval.heterogeneous.load() & (maximum_component(interval.homogeneous_scattering.load()) == 0.f),
                [&] {
                    if_(direct_pending.load() & (te < interval.end.load()), [&] { direct_pending.store(false); });
                    const auto length = interval.end.load() - stream.position.load();
                    if_(continuation_active.load(), [&] {
                        if (volumes.emissive)
                            result.source_radiance.store(
                                result.source_radiance.load() +
                                (beta.load() * interval.homogeneous_emission.load() *
                                 attenuation_integral(interval.homogeneous_extinction.load(), length)));
                        beta.store(beta.load() * (exponential(interval.homogeneous_extinction.load(), length)));
                        continuation_active.store(absolute_max_component(beta.load()) > 0.f);
                    });
                    carrier.attenuate(interval.homogeneous_extinction.load(), length);
                    stream.position.store(interval.end.load());
                    continue_();
                });
            if_(interval.candidate_rate.load() == 0.f, [&] {
                if_(direct_pending.load() & (te < interval.end.load()), [&] { direct_pending.store(false); });
                if (volumes.emissive)
                    if_(continuation_active.load(), [&] {
                        result.source_radiance.store(result.source_radiance.load() +
                                                     (scale(beta.load() * interval.homogeneous_emission.load(),
                                                            interval.end.load() - stream.position.load())));
                    });
                stream.position.store(interval.end.load());
                continue_();
            });
            while_(
                [&] {
                    return (stream.position.load() < interval.end.load()) & (invalid.load() == 0u) &
                           (continuation_active.load() | direct_pending.load());
                },
                [&] {
                    const auto candidate = stream.next(interval.candidate_rate.load());
                    if_(direct_pending.load() & (te < interval.end.load()) & (te <= candidate),
                        [&] { equi_snapshot(interval); });
                    if_(candidate >= interval.end.load(), [&] {
                        stream.position.store(interval.end.load());
                        break_();
                    });
                    if_(!continuation_active.load() & !direct_pending.load(), [&] { break_(); });
                    stream.position.store(candidate);
                    if (statistics)
                        statistics->direct_tracking_events.store(statistics->direct_tracking_events.load() + (1u));
                    const auto c = stream.coefficients(candidate);
                    check_majorant(c, interval.extinction_majorant.load(), invalid);
                    if_(invalid.load() != 0u, [&] { break_(); });
                    const auto null = splat(interval.candidate_rate.load()) - c.extinction.load();
                    const auto ps =
                        null_scatter_probability(carrier.direction.load(), c, interval.candidate_rate.load(), invalid);
                    const auto pn = 1.f - ps;
                    if_(invalid.load() != 0u, [&] { break_(); });
                    if_(continuation_active.load(), [&] {
                        if (volumes.emissive)
                            result.source_radiance.store(
                                result.source_radiance.load() +
                                (beta.load() * coefficient_ratio(c.emission.load(), interval.candidate_rate.load())));
                        if_else(
                            random(event_state) < ps,
                            [&] {
                                beta.store(
                                    beta.load() *
                                    (coefficient_ratio(
                                        coefficient_ratio(c.scattering.load(), interval.candidate_rate.load()), ps)));
                                result.continuation.collision.scattered.store(true);
                                result.continuation.collision.distance.store(candidate);
                                continuation_active.store(false);
                                if_(allow_direct & finite_endpoint & !equi_selected.load(), [&] {
                                    const auto weight = distance_mis_weight(likelihood, interval.candidate_rate.load(),
                                                                            ps, equi.density(candidate), alpha);
                                    result.direct_sample.valid.store(weight > 0.f);
                                    result.direct_sample.distance.store(candidate);
                                    result.direct_sample.scattering_weight.store(
                                        scale(beta.load(), weight / alpha.value.load()));
                                });
                            },
                            [&] {
                                if_else(
                                    pn > 0.f,
                                    [&] {
                                        beta.store(beta.load() *
                                                   (coefficient_ratio(
                                                       coefficient_ratio(null, interval.candidate_rate.load()), pn)));
                                    },
                                    [&] { beta.store(runes::float3{}); });
                                continuation_active.store(absolute_max_component(beta.load()) > 0.f);
                            });
                        check_tracking_weight(beta.load(), invalid);
                    });
                    carrier.multiply(coefficient_ratio(null, interval.candidate_rate.load()));
                    likelihood.null_event(pn);
                    if_(!carrier.nonzero.load(), [&] { direct_pending.store(false); });
                });
        });
    result.continuation.store(medium_continuation(result.continuation.collision, beta.load()));
    check_tracking_weight(result.source_radiance.load(), invalid);
    check_tracking_weight(result.direct_sample.scattering_weight.load(), invalid);
    return result;
}
} // namespace sowilo::gpu::volume
