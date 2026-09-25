#pragma once
#include "volume/traversal.hpp"
#include "volume/tracking_common.hpp"

namespace sowilo::gpu::volume {
struct RayOpticalDepth {
    Float3 homogeneous=runes::float3{};
    Float heterogeneous_length=0.f;
    Float majorant=0.f;
    Float mean_mass=0.f;
    Float residual_mass=0.f;
};
inline Float optical_depth_mean_rate(const Interval &segment) {
    const auto majorant=maximum_component(segment.heterogeneous_extinction_bound);
    const auto mean=maximum_component(segment.heterogeneous_extinction_average);
    Float rate=majorant;
    if_(mean>0.f,[&] { rate=mean; });
    return rate;
}

inline void accumulate_optical_depth(RayOpticalDepth &ray,const Interval &segment,F length) {
    ray.homogeneous+=scale(segment.homogeneous_extinction,length);
    const auto rate=maximum_component(segment.heterogeneous_extinction_bound);
    if_(rate>0.f,[&] {
        ray.heterogeneous_length+=length;
        ray.majorant+=rate*length;
        ray.mean_mass+=optical_depth_mean_rate(segment)*length;
        ray.residual_mass+=maximum_component(segment.heterogeneous_extinction_bound-
            segment.heterogeneous_extinction_minimum)*length;
    });
}

inline RayOpticalDepth measure_optical_depth(Walker &walker,F limit,UInt &invalid) {
    RayOpticalDepth result;
    Float t=0.f;
    while_([&] { return (t<limit)&(invalid==0u); },[&] {
        const auto segment=walker.interval(t,limit,false);
        check_interval(t,segment.end,invalid);
        if_(invalid!=0u,[&] { break_(); });
        accumulate_optical_depth(result,segment,segment.end-t);
        t=segment.end;
    });
    return result;
}

enum class OpticalDepthIntegrand { Extinction, MajorantResidual };

// Invert heterogeneous arc length, majorant mass, or mean mass. Return the
// requested integrand divided by the point PDF in that measure.
inline Float3 optical_depth_sample(Walker &walker,F limit,F total,F u,bool majorant_measure,UInt &invalid,
    bool mean_measure=false,OpticalDepthIntegrand integrand=OpticalDepthIntegrand::Extinction) {
    Float target=minimum(u*total,next_float_down(total)),t=0.f;
    Float3 estimate=runes::float3{};
    Bool selected=false;
    while_([&] { return (t<limit)&!selected&(invalid==0u); },[&] {
        const auto segment=walker.interval(t,limit,false);
        check_interval(t,segment.end,invalid);
        if_(invalid!=0u,[&] { break_(); });
        const auto rate=maximum_component(segment.heterogeneous_extinction_bound);
        const auto density=mean_measure?optical_depth_mean_rate(segment):
            (majorant_measure?rate:Float{1.f});
        Float mass=0.f;
        if_(rate>0.f,[&] { mass=(segment.end-t)*density; });
        if_else((mass>0.f)&(target<mass),[&] {
            const auto position=minimum(next_float_down(segment.end),
                t+target/density);
            const auto extinction=walker.heterogeneous_extinction(position);
            check_extinction(extinction,segment.heterogeneous_extinction_minimum,
                segment.heterogeneous_extinction_bound,invalid);
            // The series pivot integrates this scalar majorant in every RGB
            // channel, so its sampled control must use the same scalar rate.
            const auto value=integrand==OpticalDepthIntegrand::MajorantResidual?
                splat(rate)-extinction:extinction;
            estimate=scale(value,total/density);
            selected=true;
        },[&] { target-=mass; t=segment.end; });
    });
    return estimate;
}

// One forward scan for an ordered set of samples in a fixed ray interval.
// Cache only the current CDF interval, never a random optical-depth estimate.
struct OpticalDepthCursor {
    Float begin=0.f,end=0.f,mass_begin=0.f,mass_end=0.f,density=0.f;
    Float3 lower=runes::float3{},upper=runes::float3{};

    Float3 sample(Walker &walker,F limit,F total,F u,bool majorant_measure,UInt &invalid,
        bool mean_measure=false) {
        const auto target=minimum(u*total,next_float_down(total));
        Float3 estimate=runes::float3{};
        while_([&] { return (begin<limit)&(invalid==0u); },[&] {
            if_(begin==end,[&] {
                const auto segment=walker.interval(begin,limit,false);
                check_interval(begin,segment.end,invalid);
                end=segment.end;
                lower=segment.heterogeneous_extinction_minimum;
                upper=segment.heterogeneous_extinction_bound;
                density=0.f;
                if_(maximum_component(upper)>0.f,[&] {
                    density=mean_measure?optical_depth_mean_rate(segment):
                        (majorant_measure?maximum_component(upper):Float{1.f});
                });
                mass_end=mass_begin+(end-begin)*density;
            });
            if_(invalid!=0u,[&] { break_(); });
            if_((density>0.f)&(target<mass_end),[&] {
                const auto position=minimum(next_float_down(end),begin+(target-mass_begin)/density);
                const auto extinction=walker.heterogeneous_extinction(position);
                check_extinction(extinction,lower,upper,invalid);
                estimate=scale(extinction,total/density);
                break_();
            });
            begin=end;
            mass_begin=mass_end;
        });
        return estimate;
    }
};
inline Float optical_depth_random(UInt &state) {
    return (cast<float>(sampling::pcg_step(state)>>9u)+.5f)*0x1p-23f;
}
} // namespace sowilo::gpu::volume
