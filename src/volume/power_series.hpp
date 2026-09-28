#pragma once
#include <numbers>
#include "volume/optical_depth.hpp"
#include "core/render_settings.hpp"
#include <limits>

namespace sowilo::gpu::volume {
inline Float series_log(F value) { return log2(value) * std::numbers::ln2_v<float>; }
inline Float series_log_add(F a, F b) {
    Float result = maximum(a, b);
    if_(isfinite(result), [&] { result += series_log(1.f + exp(-absolute(a - b))); });
    return result;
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
inline UInt poisson_order(F lambda, UInt &state) {
    UInt order = 0u;
    Float clock = 0.f;
    while_([&] { return clock < lambda; },
           [&] {
               clock -= series_log(open_random(state));
               if_(clock < lambda, [&] { order += 1u; });
           });
    return order;
}
inline Float3 single_term_series(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed, UInt &invalid,
                                 UInt medium, SeriesOrderDistribution distribution,
                                 TrackingStatistics *statistics = nullptr, const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false);
    const auto ray = prepared ? *prepared : measure_optical_depth(walker, limit, invalid);
    UInt state = seed, order = 0u;
    Float3 factors = runes::float3{1, 1, 1};
    Float3 log_factors = runes::float3{};
    Float log_coefficient = 0.f;
    if_(ray.majorant > 0.f, [&] {
        const auto q = ray.majorant / (1.f + ray.majorant);
        if (distribution == SeriesOrderDistribution::Poisson) {
            order = poisson_order(ray.majorant, state);
        } else {
            order = cast<unsigned>(log2(open_random(state)) / log2(q));
            const auto p = 1.f / (1.f + ray.majorant);
            log_coefficient = -ray.majorant - log2(p) * std::numbers::ln2_v<float>;
        }
        for_(order, [&](UInt i) {
            const auto sample = optical_depth_sample(walker, limit, ray.majorant, open_random(state),
                                                     OpticalDepthMeasure::Majorant, invalid);
            const auto ratio =
                make_float3(1.f - extract<0>(sample) / ray.majorant, 1.f - extract<1>(sample) / ray.majorant,
                            1.f - extract<2>(sample) / ray.majorant);
            if (distribution == SeriesOrderDistribution::Poisson)
                factors = factors * ratio;
            else {
                log_factors += series_log_components(ratio);
                log_coefficient += log2(ray.majorant / ((cast<float>(i) + 1.f) * q)) * std::numbers::ln2_v<float>;
            }
        });
    });
    const auto attenuation = exponential(ray.homogeneous, Float{1.f});
    Float3 result = attenuation * factors;
    if (distribution == SeriesOrderDistribution::Geometric)
        result = attenuation * series_exp_components(log_factors + splat(log_coefficient));
    check_tracking_weight(result, invalid);
    return result;
}

// log P(N>=n), starting from log P(N=n). Sum the positive tail instead of
// subtracting a CDF from one. Stop only when a geometric upper bound on the
// remaining numerical sum is below FP32 precision; this does not cap N.
inline Float poisson_log_survival(F lambda, U n, F log_pmf) {
    Float result = log_pmf, term = log_pmf;
    UInt k = n;
    Bool running = true;
    while_([&] { return running; },
           [&] {
               const auto ratio = lambda / cast<float>(k + 1u);
               if_(ratio < 1.f, [&] {
                   const auto remainder = term + series_log(ratio) - series_log(1.f - ratio);
                   if_(remainder < result - 16.6355323f, [&] { running = false; });
               });
               if_(running, [&] {
                   k += 1u;
                   term += series_log(lambda / cast<float>(k));
                   result = series_log_add(result, term);
               });
           });
    if_(n == 0u, [&] { result = 0.f; });
    return result;
}

// Find the first order containing at least 99% of Poisson(lambda) mass.
// Relative weights around the mode avoid exp(-lambda) underflow.
inline UInt poisson_cmf_99(F lambda) {
    UInt mode = cast<unsigned>(lambda), k = mode;
    Float weight = 1.f, lower = 0.f;
    while_([&] { return k > 0u; },
           [&] {
               weight *= cast<float>(k) / lambda;
               lower += weight;
               k -= 1u;
           });
    Float total = lower + 1.f;
    weight = 1.f;
    k = mode;
    while_([&] { return weight > total * 1e-8f; },
           [&] {
               k += 1u;
               weight *= lambda / cast<float>(k);
               total += weight;
           });
    Float cumulative = lower + 1.f;
    weight = 1.f;
    k = mode;
    if_else(
        cumulative >= .99f * total,
        [&] {
            while_([&] { return (k > 0u) & (cumulative - weight >= .99f * total); },
                   [&] {
                       cumulative -= weight;
                       weight *= cast<float>(k) / lambda;
                       k -= 1u;
                   });
        },
        [&] {
            while_([&] { return cumulative < .99f * total; },
                   [&] {
                       k += 1u;
                       weight *= lambda / cast<float>(k);
                       cumulative += weight;
                   });
        });
    return k;
}

inline Float3 truncated_series(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed, UInt &invalid,
                               UInt medium, TransmittanceKind scheme, TrackingStatistics *statistics = nullptr,
                               const RayOpticalDepth *prepared = nullptr) {
    Walker walker(volumes, origin, direction, limit, medium, false, statistics, false);
    const auto ray = prepared ? *prepared : measure_optical_depth(walker, limit, invalid);
    Float3 log_sum = runes::float3{}, log_term = runes::float3{};
    UInt state = seed, order = 0u;
    if_(ray.majorant > 0.f, [&] {
        auto sample_residual = [&] {
            // Kettunen et al. 2021, Sec. 5: CMF uses the super-voxel mean PDF.
            // Georgiev et al.'s pseries_cdf.cpp weights (mu_bar(t)-mu(t))/p(t).
            // Subtract the local majorant before dividing by p, not the global
            // pivot after it: those are equivalent only for the majorant PDF.
            if (scheme == TransmittanceKind::PowerSeriesCmf)
                return optical_depth_sample(walker, limit, ray.mean_mass, open_random(state), OpticalDepthMeasure::Mean,
                                            invalid, OpticalDepthIntegrand::MajorantResidual);
            return splat(ray.majorant) - optical_depth_sample(walker, limit, ray.majorant, open_random(state),
                                                              OpticalDepthMeasure::Majorant, invalid);
        };
        if (scheme == TransmittanceKind::PowerSeriesTruncated) {
            // Georgiev et al. 2019, Eq. 28: Poisson prefix length and Q_k.
            // Backward Horner evaluation needs no per-order scratch. Reversing
            // the IID samples preserves the distribution of the prefix sum.
            order = poisson_order(ray.majorant, state);
            Float log_pmf = -ray.majorant;
            for_(order, [&](UInt i) { log_pmf += series_log(ray.majorant / cast<float>(i + 1u)); });
            Float log_survival = poisson_log_survival(ray.majorant, order, log_pmf);
            log_sum = splat(-log_survival);
            while_([&] { return (order > 0u) & (invalid == 0u); },
                   [&] {
                       const auto log_k = series_log(cast<float>(order));
                       log_pmf += log_k - series_log(ray.majorant);
                       log_survival = series_log_add(log_survival, log_pmf);
                       if_(order == 1u, [&] { log_survival = 0.f; });
                       log_sum = series_log_add_components(
                           splat(-log_survival), series_log_components(sample_residual()) - splat(log_k) + log_sum);
                       order -= 1u;
                   });
        }
        if (scheme == TransmittanceKind::PowerSeriesRecursive) {
            // Eq. 29--30 / author's pseries_cumulative.cpp: continuation
            // depends on the newly sampled cumulative weight, not just k.
            log_sum = splat(Float{-std::numeric_limits<float>::infinity()});
            Bool running = true;
            while_([&] { return running & (invalid == 0u); },
                   [&] {
                       log_sum = series_log_add_components(log_sum, log_term);
                       order += 1u;
                       const auto next =
                           log_term + series_log_components(sample_residual()) - splat(series_log(cast<float>(order)));
                       const auto log_probability = minimum(maximum_component(next), 0.f);
                       if_else(
                           series_log(open_random(state)) < log_probability,
                           [&] { log_term = next - splat(log_probability); }, [&] { running = false; });
                   });
        }
        if (scheme == TransmittanceKind::PowerSeriesCmf || scheme == TransmittanceKind::PowerSeriesCmfMajorant) {
            // Match pseries_cdf.cpp: include the term after the 99% crossing.
            // Both guides share this roulette. Under the majorant PDF each
            // residual sample Y lies in [0, B], so the tail factor Y/B <= 1.
            const auto guaranteed = poisson_cmf_99(ray.majorant) + 1u;
            Bool running = true;
            while_([&] { return running & (invalid == 0u); },
                   [&] {
                       Float continuation = 1.f;
                       if_(order >= guaranteed, [&] { continuation = ray.majorant / cast<float>(order + 1u); });
                       if_else(
                           open_random(state) < continuation,
                           [&] {
                               order += 1u;
                               log_term += series_log_components(sample_residual()) -
                                           splat(series_log(cast<float>(order) * continuation));
                               log_sum = series_log_add_components(log_sum, log_term);
                           },
                           [&] { running = false; });
                   });
        }
    });
    const auto result = series_exp_components(log_sum - splat(ray.majorant) - ray.homogeneous);
    check_tracking_weight(result, invalid);
    return result;
}
} // namespace sowilo::gpu::volume
