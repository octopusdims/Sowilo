#pragma once
#include "volume/traversal.hpp"
#include "volume/tracking_common.hpp"

namespace sowilo::gpu::volume {
struct RayOpticalDepth {
    Var<runes::float3> homogeneous = runes::float3{};
    Var<float> heterogeneous_length = 0.f;
    Var<float> majorant = 0.f;
    Var<float> mean_mass = 0.f;
    Var<float> residual_mass = 0.f;
    RayOpticalDepth clone() const {
        return {homogeneous.load(), heterogeneous_length.load(), majorant.load(), mean_mass.load(),
                residual_mass.load()};
    }
};
inline Float optical_depth_mean_rate(const Interval &segment) {
    const auto majorant = maximum_component(segment.heterogeneous_extinction_bound.load());
    const auto mean = maximum_component(segment.heterogeneous_extinction_average.load());
    Var<float> rate = majorant;
    if_(mean > 0.f, [&] { rate.store(mean); });
    return rate.load();
}

inline void accumulate_optical_depth(RayOpticalDepth &ray, const Interval &segment, F length) {
    ray.homogeneous.store(ray.homogeneous.load() + (scale(segment.homogeneous_extinction.load(), length)));
    const auto rate = maximum_component(segment.heterogeneous_extinction_bound.load());
    if_(rate > 0.f, [&] {
        ray.heterogeneous_length.store(ray.heterogeneous_length.load() + (length));
        ray.majorant.store(ray.majorant.load() + (rate * length));
        ray.mean_mass.store(ray.mean_mass.load() + (optical_depth_mean_rate(segment) * length));
        ray.residual_mass.store(ray.residual_mass.load() +
                                (maximum_component(segment.heterogeneous_extinction_bound.load() -
                                                   segment.heterogeneous_extinction_minimum.load()) *
                                 length));
    });
}

inline RayOpticalDepth measure_optical_depth(Walker &walker, F limit, Var<std::uint32_t> &invalid) {
    RayOpticalDepth result;
    Var<float> t = 0.f;
    while_([&] { return (t.load() < limit) & (invalid.load() == 0u); },
           [&] {
               const auto segment = walker.interval(t.load(), limit, false);
               check_interval(t.load(), segment.end.load(), invalid);
               if_(invalid.load() != 0u, [&] { break_(); });
               accumulate_optical_depth(result, segment, segment.end.load() - t.load());
               t.store(segment.end.load());
           });
    return result;
}

enum class OpticalDepthIntegrand { Extinction, MajorantResidual };
enum class OpticalDepthMeasure { Length, Majorant, Mean };
inline Float optical_depth_density(const Interval &segment, OpticalDepthMeasure measure) {
    if (measure == OpticalDepthMeasure::Mean) return optical_depth_mean_rate(segment);
    if (measure == OpticalDepthMeasure::Majorant)
        return maximum_component(segment.heterogeneous_extinction_bound.load());
    return Float{1.f};
}

// One forward scan for an ordered set of samples in a fixed ray interval.
// Cache only the current CDF interval, never a random optical-depth estimate.
struct OpticalDepthCursor {
    Var<float> begin = 0.f, end = 0.f, mass_begin = 0.f, mass_end = 0.f, density = 0.f;
    Var<runes::float3> lower = runes::float3{}, upper = runes::float3{};

    Float3 sample(Walker &walker, F limit, F total, F u, OpticalDepthMeasure measure, Var<std::uint32_t> &invalid,
                  OpticalDepthIntegrand integrand = OpticalDepthIntegrand::Extinction) {
        const auto target = minimum(u * total, next_float_down(total));
        Var<runes::float3> estimate = runes::float3{};
        while_([&] { return (begin.load() < limit) & (invalid.load() == 0u); },
               [&] {
                   if_(begin.load() == end.load(), [&] {
                       const auto segment = walker.interval(begin.load(), limit, false);
                       check_interval(begin.load(), segment.end.load(), invalid);
                       end.store(segment.end.load());
                       lower.store(segment.heterogeneous_extinction_minimum.load());
                       upper.store(segment.heterogeneous_extinction_bound.load());
                       density.store(0.f);
                       if_(maximum_component(upper.load()) > 0.f,
                           [&] { density.store(optical_depth_density(segment, measure)); });
                       mass_end.store(mass_begin.load() + (end.load() - begin.load()) * density.load());
                   });
                   if_(invalid.load() != 0u, [&] { break_(); });
                   if_((density.load() > 0.f) & (target < mass_end.load()), [&] {
                       const auto position = minimum(next_float_down(end.load()),
                                                     begin.load() + (target - mass_begin.load()) / density.load());
                       const auto extinction = walker.heterogeneous_extinction(position);
                       check_extinction(extinction, lower.load(), upper.load(), invalid);
                       const auto value = integrand == OpticalDepthIntegrand::MajorantResidual
                                              ? splat(maximum_component(upper.load())) - extinction
                                              : extinction;
                       estimate.store(scale(value, total / density.load()));
                       break_();
                   });
                   begin.store(end.load());
                   mass_begin.store(mass_end.load());
               });
        return estimate.load();
    }
};
inline Float3 optical_depth_sample(Walker &walker, F limit, F total, F u, OpticalDepthMeasure measure,
                                   Var<std::uint32_t> &invalid,
                                   OpticalDepthIntegrand integrand = OpticalDepthIntegrand::Extinction) {
    OpticalDepthCursor cursor;
    return cursor.sample(walker, limit, total, u, measure, invalid, integrand);
}
} // namespace sowilo::gpu::volume
