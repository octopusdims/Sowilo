#pragma once
#include <numbers>
#include "volume/optical_depth.hpp"
#include "core/render_settings.hpp"
#include <limits>

namespace sowilo::gpu::volume {
inline Float series_log(F value) { return log2(value) * std::numbers::ln2_v<float>; }
inline Float series_log_add(F a, F b) {
    Var<float> result = maximum(a, b);
    if_(isfinite(result.load()), [&] { result.store(result.load() + (series_log(1.f + exp(-absolute(a - b))))); });
    return result.load();
}
inline Float3 series_log_components(V3 value) {
    return make_float3(series_log(extract<0>(value)), series_log(extract<1>(value)), series_log(extract<2>(value)));
}
inline Float3 series_exp_components(V3 value) {
    return make_float3(exp(extract<0>(value)), exp(extract<1>(value)), exp(extract<2>(value)));
}
inline Float3 series_log_add_components(V3 a, V3 b) {
    return make_float3(series_log_add(extract<0>(a), extract<0>(b)), series_log_add(extract<1>(a), extract<1>(b)),
                       series_log_add(extract<2>(a), extract<2>(b)));
}
inline UInt poisson_order(F lambda, Var<std::uint32_t> &state) {
    Var<std::uint32_t> order = 0u;
    Var<float> clock = 0.f;
    while_([&] { return clock.load() < lambda; },
           [&] {
               clock.store(clock.load() - (series_log(open_random(state))));
               if_(clock.load() < lambda, [&] { order.store(order.load() + (1u)); });
           });
    return order.load();
}
inline Float3 single_term_series(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                                 Var<std::uint32_t> &invalid, UInt medium, SeriesOrderDistribution distribution,
                                 TrackingStatistics *statistics = nullptr, const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false, QueryRole::Extinction);
    const auto ray = prepared ? prepared->clone() : measure_optical_depth(walker, limit, invalid);
    Var<std::uint32_t> state = seed, order = 0u;
    Var<runes::float3> factors = runes::float3{1, 1, 1};
    Var<runes::float3> log_factors = runes::float3{};
    Var<float> log_coefficient = 0.f;
    if_(ray.majorant.load() > 0.f, [&] {
        const auto q = ray.majorant.load() / (1.f + ray.majorant.load());
        if (distribution == SeriesOrderDistribution::Poisson) {
            order.store(poisson_order(ray.majorant.load(), state));
        } else {
            order.store(cast<unsigned>(log2(open_random(state)) / log2(q)));
            const auto p = 1.f / (1.f + ray.majorant.load());
            log_coefficient.store(-ray.majorant.load() - log2(p) * std::numbers::ln2_v<float>);
        }
        for_(order.load(), [&](UInt i) {
            const auto sample = optical_depth_sample(walker, limit, ray.majorant.load(), open_random(state),
                                                     OpticalDepthMeasure::Majorant, invalid);
            const auto ratio = make_float3(1.f - extract<0>(sample) / ray.majorant.load(),
                                           1.f - extract<1>(sample) / ray.majorant.load(),
                                           1.f - extract<2>(sample) / ray.majorant.load());
            if (distribution == SeriesOrderDistribution::Poisson)
                factors.store(factors.load() * ratio);
            else {
                log_factors.store(log_factors.load() + (series_log_components(ratio)));
                log_coefficient.store(
                    log_coefficient.load() +
                    (log2(ray.majorant.load() / ((cast<float>(i) + 1.f) * q)) * std::numbers::ln2_v<float>));
            }
        });
    });
    const auto attenuation = exponential(ray.homogeneous.load(), Float{1.f});
    Var<runes::float3> result = attenuation * factors.load();
    if (distribution == SeriesOrderDistribution::Geometric)
        result.store(attenuation * series_exp_components(log_factors.load() + splat(log_coefficient.load())));
    check_tracking_weight(result.load(), invalid);
    return result.load();
}

// log P(N>=n), starting from log P(N=n). Sum the positive tail instead of
// subtracting a CDF from one. Stop only when a geometric upper bound on the
// remaining numerical sum is below FP32 precision; this does not cap N.
inline Float poisson_log_survival(F lambda, U n, F log_pmf) {
    Var<float> result = log_pmf, term = log_pmf;
    Var<std::uint32_t> k = n;
    Var<bool> running = true;
    while_([&] { return running.load(); },
           [&] {
               const auto ratio = lambda / cast<float>(k.load() + 1u);
               if_(ratio < 1.f, [&] {
                   const auto remainder = term.load() + series_log(ratio) - series_log(1.f - ratio);
                   if_(remainder < result.load() - 16.6355323f, [&] { running.store(false); });
               });
               if_(running.load(), [&] {
                   k.store(k.load() + (1u));
                   term.store(term.load() + (series_log(lambda / cast<float>(k.load()))));
                   result.store(series_log_add(result.load(), term.load()));
               });
           });
    if_(n == 0u, [&] { result.store(0.f); });
    return result.load();
}

// Find the first order containing at least 99% of Poisson(lambda) mass.
// Relative weights around the mode avoid exp(-lambda) underflow.
inline UInt poisson_cmf_99(F lambda) {
    Var<std::uint32_t> mode = cast<unsigned>(lambda), k = mode.load();
    Var<float> weight = 1.f, lower = 0.f;
    while_([&] { return k.load() > 0u; },
           [&] {
               weight.store(weight.load() * (cast<float>(k.load()) / lambda));
               lower.store(lower.load() + (weight.load()));
               k.store(k.load() - (1u));
           });
    Var<float> total = lower.load() + 1.f;
    weight.store(1.f);
    k.store(mode.load());
    while_([&] { return weight.load() > total.load() * 1e-8f; },
           [&] {
               k.store(k.load() + (1u));
               weight.store(weight.load() * (lambda / cast<float>(k.load())));
               total.store(total.load() + (weight.load()));
           });
    Var<float> cumulative = lower.load() + 1.f;
    weight.store(1.f);
    k.store(mode.load());
    if_else(
        cumulative.load() >= .99f * total.load(),
        [&] {
            while_([&] { return (k.load() > 0u) & (cumulative.load() - weight.load() >= .99f * total.load()); },
                   [&] {
                       cumulative.store(cumulative.load() - (weight.load()));
                       weight.store(weight.load() * (cast<float>(k.load()) / lambda));
                       k.store(k.load() - (1u));
                   });
        },
        [&] {
            while_([&] { return cumulative.load() < .99f * total.load(); },
                   [&] {
                       k.store(k.load() + (1u));
                       weight.store(weight.load() * (lambda / cast<float>(k.load())));
                       cumulative.store(cumulative.load() + (weight.load()));
                   });
        });
    return k.load();
}

inline Float3 truncated_series(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed,
                               Var<std::uint32_t> &invalid, UInt medium, TransmittanceKind scheme,
                               TrackingStatistics *statistics = nullptr, const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false, QueryRole::Extinction);
    const auto ray = prepared ? prepared->clone() : measure_optical_depth(walker, limit, invalid);
    Var<runes::float3> log_sum = runes::float3{}, log_term = runes::float3{};
    Var<std::uint32_t> state = seed, order = 0u;
    if_(ray.majorant.load() > 0.f, [&] {
        auto sample_residual = [&] {
            // Kettunen et al. 2021, Sec. 5: CMF uses the super-voxel mean PDF.
            // Georgiev et al.'s pseries_cdf.cpp weights (mu_bar(t)-mu(t))/p(t).
            // Subtract the local majorant before dividing by p, not the global
            // pivot after it: those are equivalent only for the majorant PDF.
            if (scheme == TransmittanceKind::PowerSeriesCmf)
                return optical_depth_sample(walker, limit, ray.mean_mass.load(), open_random(state),
                                            OpticalDepthMeasure::Mean, invalid,
                                            OpticalDepthIntegrand::MajorantResidual);
            return splat(ray.majorant.load()) - optical_depth_sample(walker, limit, ray.majorant.load(),
                                                                     open_random(state), OpticalDepthMeasure::Majorant,
                                                                     invalid);
        };
        if (scheme == TransmittanceKind::PowerSeriesTruncated) {
            // Georgiev et al. 2019, Eq. 28: Poisson prefix length and Q_k.
            // Backward Horner evaluation needs no per-order scratch. Reversing
            // the IID samples preserves the distribution of the prefix sum.
            order.store(poisson_order(ray.majorant.load(), state));
            Var<float> log_pmf = -ray.majorant.load();
            for_(order.load(), [&](UInt i) {
                log_pmf.store(log_pmf.load() + (series_log(ray.majorant.load() / cast<float>(i + 1u))));
            });
            Var<float> log_survival = poisson_log_survival(ray.majorant.load(), order.load(), log_pmf.load());
            log_sum.store(splat(-log_survival.load()));
            while_([&] { return (order.load() > 0u) & (invalid.load() == 0u); },
                   [&] {
                       const auto log_k = series_log(cast<float>(order.load()));
                       log_pmf.store(log_pmf.load() + (log_k - series_log(ray.majorant.load())));
                       log_survival.store(series_log_add(log_survival.load(), log_pmf.load()));
                       if_(order.load() == 1u, [&] { log_survival.store(0.f); });
                       log_sum.store(series_log_add_components(splat(-log_survival.load()),
                                                               series_log_components(sample_residual()) - splat(log_k) +
                                                                   log_sum.load()));
                       order.store(order.load() - (1u));
                   });
        }
        if (scheme == TransmittanceKind::PowerSeriesRecursive) {
            // Eq. 29--30 / author's pseries_cumulative.cpp: continuation
            // depends on the newly sampled cumulative weight, not just k.
            log_sum.store(splat(Float{-std::numeric_limits<float>::infinity()}));
            Var<bool> running = true;
            while_([&] { return running.load() & (invalid.load() == 0u); },
                   [&] {
                       log_sum.store(series_log_add_components(log_sum.load(), log_term.load()));
                       order.store(order.load() + (1u));
                       const auto next = log_term.load() + series_log_components(sample_residual()) -
                                         splat(series_log(cast<float>(order.load())));
                       const auto log_probability = minimum(maximum_component(next), 0.f);
                       if_else(
                           series_log(open_random(state)) < log_probability,
                           [&] { log_term.store(next - splat(log_probability)); }, [&] { running.store(false); });
                   });
        }
        if (scheme == TransmittanceKind::PowerSeriesCmf || scheme == TransmittanceKind::PowerSeriesCmfMajorant) {
            // Match pseries_cdf.cpp: include the term after the 99% crossing.
            // Both guides share this roulette. Under the majorant PDF each
            // residual sample Y lies in [0, B], so the tail factor Y/B <= 1.
            const auto guaranteed = poisson_cmf_99(ray.majorant.load()) + 1u;
            Var<bool> running = true;
            while_([&] { return running.load() & (invalid.load() == 0u); },
                   [&] {
                       Var<float> continuation = 1.f;
                       if_(order.load() >= guaranteed,
                           [&] { continuation.store(ray.majorant.load() / cast<float>(order.load() + 1u)); });
                       if_else(
                           open_random(state) < continuation.load(),
                           [&] {
                               order.store(order.load() + (1u));
                               log_term.store(log_term.load() +
                                              (series_log_components(sample_residual()) -
                                               splat(series_log(cast<float>(order.load()) * continuation.load()))));
                               log_sum.store(series_log_add_components(log_sum.load(), log_term.load()));
                           },
                           [&] { running.store(false); });
                   });
        }
    });
    const auto result = series_exp_components(log_sum.load() - splat(ray.majorant.load()) - ray.homogeneous.load());
    check_tracking_weight(result, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
