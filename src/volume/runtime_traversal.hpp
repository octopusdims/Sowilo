#pragma once
#include "volume/runtime_medium_query.hpp"
#include "volume/interval.hpp"
#include "volume/tracking_options.hpp"
#include <utility>

namespace sowilo::gpu::volume {
// These wrappers remove only flags absent from every uploaded region.
// Conservative manual summaries record the original runtime branch.
template<class Visitor>
inline void runtime_if_region_capability(const TableRegion &region,unsigned mask,Visitor &&visitor) {
    if(region.tables.recording.may_have_region(mask))
        if_(region.has(mask),std::forward<Visitor>(visitor));
}
template<class Visitor,class Fallback>
inline void runtime_region_capability_branch(const TableRegion &region,unsigned mask,Visitor &&visitor,Fallback &&fallback) {
    if(region.tables.recording.may_have_region(mask))
        if_else(region.has(mask),std::forward<Visitor>(visitor),std::forward<Fallback>(fallback));
    else fallback();
}
struct RuntimeControlCell {
    UInt index=0u;
    Float3 lower=runes::float3{},upper=runes::float3{};
};
inline Float runtime_forward(F p,F d) {
    Float q=p;
    if_(d>0.f,[&]{q=next_float_up(q);if_(q==0.f,[&]{q=0x1p-126f;});});
    if_(d<0.f,[&]{q=next_float_down(q);if_(q==0.f,[&]{q=-0x1p-126f;});});
    return q;
}
inline RuntimeControlCell runtime_control_cell(const RuntimeRayRegionGeometry &ray,F t) {
    RuntimeControlCell result;
    result.lower=xyz(ray.region.value(8));result.upper=xyz(ray.region.value(9));
    const auto p=ray.local(t);
    const auto q=make_float3(runtime_forward(extract<0>(p),extract<0>(ray.direction)),
                             runtime_forward(extract<1>(p),extract<1>(ray.direction)),
                             runtime_forward(extract<2>(p),extract<2>(ray.direction)));
    UInt4 node=ray.region.cell(result.index);
    while_([&]{return extract<0>(node)!=0u;},[&] {
        const auto mid=scale(result.lower+result.upper,.5f);UInt child=0u;
        Float lx=extract<0>(result.lower),ly=extract<1>(result.lower),lz=extract<2>(result.lower);
        Float hx=extract<0>(result.upper),hy=extract<1>(result.upper),hz=extract<2>(result.upper);
        if_else(extract<0>(q)>=extract<0>(mid),[&]{child+=4u;lx=extract<0>(mid);},[&]{hx=extract<0>(mid);});
        if_else(extract<1>(q)>=extract<1>(mid),[&]{child+=2u;ly=extract<1>(mid);},[&]{hy=extract<1>(mid);});
        if_else(extract<2>(q)>=extract<2>(mid),[&]{child+=1u;lz=extract<2>(mid);},[&]{hz=extract<2>(mid);});
        result.lower=make_float3(lx,ly,lz);result.upper=make_float3(hx,hy,hz);
        result.index=extract<0>(node)+child;node=ray.region.cell(result.index);
    });
    return result;
}
inline Float3 runtime_add_upper(V3 a,V3 b) {
    auto component=[](F x,F y){Float result=x;if_(y>0.f,[&]{result=next_float_up(x+y);});return result;};
    return make_float3(component(extract<0>(a),extract<0>(b)),component(extract<1>(a),extract<1>(b)),
                       component(extract<2>(a),extract<2>(b)));
}
inline Float3 runtime_add_lower(V3 a,V3 b) {
    return make_float3(maximum(next_float_down(extract<0>(a)+extract<0>(b)),0.f),
                       maximum(next_float_down(extract<1>(a)+extract<1>(b)),0.f),
                       maximum(next_float_down(extract<2>(a)+extract<2>(b)),0.f));
}
inline Float3 runtime_add_signed(V3 a,V3 b,bool upper) {
    const auto sum=a+b;
    if(upper)return make_float3(next_float_up(extract<0>(sum)),next_float_up(extract<1>(sum)),next_float_up(extract<2>(sum)));
    return make_float3(next_float_down(extract<0>(sum)),next_float_down(extract<1>(sum)),next_float_down(extract<2>(sum)));
}

class RuntimeTraversalCursor {
    const RuntimeMediumRayQuery &query;
    TrackingStatistics *statistics;
    bool trilinear;
    void interval_region(const RuntimeRayRegionGeometry &ray,F t,Interval &result) const {
        const auto &v=ray.region;
        result.end=minimum(result.end,ray.exit);
        runtime_region_capability_branch(v,volume_table::Grid,[&] {
            result.heterogeneous=true;
            runtime_if_region_capability(v,volume_table::ScatteringSupport,[&]{result.scattering_varying=true;});
            if(query.includes_emission())runtime_if_region_capability(v,volume_table::Emissive,[&]{result.emission_varying=true;});
            const auto cell=runtime_control_cell(ray,t);
            auto axis=[&](F o,F d,F lo,F hi) {
                const auto next=maximum(next_float_up(t),0x1p-126f);
                if_(d>0.f,[&]{result.end=minimum(result.end,maximum(next,(hi-o)/d));});
                if_(d<0.f,[&]{result.end=minimum(result.end,maximum(next,(lo-o)/d));});
            };
            axis(extract<0>(ray.origin),extract<0>(ray.direction),extract<0>(cell.lower),extract<0>(cell.upper));
            axis(extract<1>(ray.origin),extract<1>(ray.direction),extract<1>(cell.lower),extract<1>(cell.upper));
            axis(extract<2>(ray.origin),extract<2>(ray.direction),extract<2>(cell.lower),extract<2>(cell.upper));
            const auto hi=v.cell_value(cell.index,0),lo=v.cell_value(cell.index,1),mean=v.cell_value(cell.index,2);
            Float3 guide=scale(xyz(v.value(11)),extract<3>(mean)*extract<3>(v.value(3)));
            runtime_if_region_capability(v,volume_table::Material,[&]{guide=xyz(hi)*runtime_field_upper(v.tables,extract<1>(v.material()));});
            result.scattering_average+=guide;
            if(query.includes_emission())runtime_if_region_capability(v,volume_table::Emissive,[&]{result.grid_source_bound+=extract<3>(hi)*extract<3>(v.value(3));});
            result.heterogeneous_extinction_bound=runtime_add_upper(result.heterogeneous_extinction_bound,xyz(hi));
            result.heterogeneous_extinction_minimum=runtime_add_lower(result.heterogeneous_extinction_minimum,xyz(lo));
            result.heterogeneous_extinction_average+=xyz(mean);
            result.heterogeneous_extinction_control+=xyz(v.cell_value(cell.index,3));
            Float rate=maximum_component(xyz(hi));
            if_(rate>0.f,[&]{result.extinction_majorant=next_float_up(result.extinction_majorant+rate);});
            const auto emission_rate=extract<3>(v.value(4));
            if(query.includes_emission())
                if_((emission_rate>0.f)&(extract<3>(hi)>0.f)&(rate==0.f),[&]{rate=emission_rate;});
            if_(rate>0.f,[&]{result.candidate_rate=next_float_up(result.candidate_rate+rate);});
        },[&] {
            const auto upper=v.extinction_upper();
            runtime_region_capability_branch(v,volume_table::ExtinctionVarying,[&] {
                result.heterogeneous=true;
                result.heterogeneous_extinction_bound=runtime_add_upper(result.heterogeneous_extinction_bound,upper);
                result.heterogeneous_extinction_minimum=runtime_add_lower(result.heterogeneous_extinction_minimum,v.extinction_lower());
                result.heterogeneous_extinction_average+=xyz(v.cell_value(UInt{0u},2));
                result.heterogeneous_extinction_control+=xyz(v.cell_value(UInt{0u},3));
                const auto rate=maximum_component(upper);
                if_(rate>0.f,[&] {
                    result.extinction_majorant=next_float_up(result.extinction_majorant+rate);
                    result.candidate_rate=next_float_up(result.candidate_rate+rate);
                });
            },[&]{result.homogeneous_extinction+=v.extinction_proxy();});
            Float3 scattering=xyz(v.value(11));
            runtime_if_region_capability(v,volume_table::Material,[&] {
                Float3 extinction=v.extinction_proxy();
                runtime_if_region_capability(v,volume_table::ExtinctionVarying,[&]{extinction=upper;});
                // A conservative bound is a support proxy, not the physical
                // coefficient of the constant functional integral.
                scattering=extinction*runtime_field_upper(v.tables,extract<1>(v.material()));
            });
            result.scattering_average+=scattering;
            runtime_region_capability_branch(v,volume_table::ScatteringVarying,[&]{result.scattering_varying=true;result.heterogeneous=true;},
                     [&]{result.homogeneous_scattering+=scattering;});
            if(query.includes_emission()) {
                runtime_region_capability_branch(v,volume_table::EmissionVarying,[&] {
                    result.grid_source_bound+=1.f;result.emission_varying=true;result.heterogeneous=true;
                },[&] {
                    runtime_region_capability_branch(v,volume_table::Thermal,[&] {
                        result.homogeneous_emission+=runtime_coefficients(v,ray.local(t),Float{1.f}).emission;
                    },[&]{result.homogeneous_emission+=xyz(v.value(12));});
                });
            }
        });
    }
    void polynomial_region(const RuntimeRayRegionGeometry &ray,F t,Interval &result) const {
        const auto &v=ray.region;
        runtime_region_capability_branch(v,volume_table::Grid,[&] {
            runtime_if_region_capability(v,volume_table::TrilinearControl,[&] {
                const auto cell=runtime_control_cell(ray,t);
                const auto extent=cell.upper-cell.lower,offset=ray.local(t)-cell.lower;
                const auto delta=scale(ray.direction,result.polynomial.length);
                const auto px=extract<0>(offset)/extract<0>(extent),qx=extract<0>(delta)/extract<0>(extent);
                const auto py=extract<1>(offset)/extract<1>(extent),qy=extract<1>(delta)/extract<1>(extent);
                const auto pz=extract<2>(offset)/extract<2>(extent),qz=extract<2>(delta)/extract<2>(extent);
                auto along_y=[&](V4 values) {
                    const auto dz0=extract<1>(values)-extract<0>(values),dz1=extract<3>(values)-extract<2>(values);
                    const auto a0=extract<0>(values)+dz0*pz,a1=dz0*qz;
                    const auto b0=extract<2>(values)+dz1*pz,b1=dz1*qz;
                    return std::array<Float,3>{Float{a0+(b0-a0)*py},Float{a1+(b1-a1)*py+(b0-a0)*qy},Float{(b1-a1)*qy}};
                };
                const auto a=along_y(v.cell_value(cell.index,6)),b=along_y(v.cell_value(cell.index,7));
                const std::array<Float,4> c{Float{a[0]+(b[0]-a[0])*px},
                    Float{a[1]+(b[1]-a[1])*px+(b[0]-a[0])*qx},Float{a[2]+(b[2]-a[2])*px+(b[1]-a[1])*qx},
                    Float{(b[2]-a[2])*qx}};
                const auto proxy=v.extinction_proxy();const auto density_scale=extract<3>(v.value(3));
                for(unsigned i=0;i<4;++i)result.polynomial.c[i]+=scale(proxy,c[i]*density_scale);
                result.residual_minimum=runtime_add_signed(result.residual_minimum,xyz(v.cell_value(cell.index,4)),false);
                result.residual_maximum=runtime_add_signed(result.residual_maximum,xyz(v.cell_value(cell.index,5)),true);
            });
        },[&] {
            runtime_if_region_capability(v,volume_table::ExtinctionVarying,[&] {
                result.polynomial.c[0]+=xyz(v.cell_value(UInt{0u},3));
                result.residual_minimum=runtime_add_signed(result.residual_minimum,xyz(v.cell_value(UInt{0u},4)),false);
                result.residual_maximum=runtime_add_signed(result.residual_maximum,xyz(v.cell_value(UInt{0u},5)),true);
            });
        });
    }
  public:
    explicit RuntimeTraversalCursor(const RuntimeMediumRayQuery &q,TrackingStatistics *stats=nullptr,bool control=true)
        :query(q),statistics(stats),trilinear(q.trilinear()&&control) {query.enable_density_cache();}
    void reset() {query.reset();}
    Interval interval(F t,F limit,bool control=true) {
        if(statistics)statistics->intervals+=1u;
        Interval result{query.next_entry(t,limit)};
        query.for_each_active(t,[&](const RuntimeRayRegionGeometry &ray){interval_region(ray,t,result);});
        if(trilinear&&control) {
            result.polynomial.varying=true;result.polynomial.begin=t;result.polynomial.length=result.end-t;
            query.for_each_active(t,[&](const RuntimeRayRegionGeometry &ray){polynomial_region(ray,t,result);});
        }
        const auto h=maximum_component(result.homogeneous_extinction);
        if_((result.extinction_majorant>0.f)|(h>0.f),[&]{result.extinction_majorant=next_float_up(result.extinction_majorant+h);});
        if_((result.candidate_rate>0.f)|(h>0.f),[&]{result.candidate_rate=next_float_up(result.candidate_rate+h);});
        if_(query.geometry_failed(),[&]{result.end=runtime_geometry_nan();});
        return result;
    }
    Coefficients coefficients(F t) {
        if(statistics)statistics->extinction_queries+=1u;
        Coefficients result;
        query.for_each_active(t,[&](const RuntimeRayRegionGeometry &ray) {
            const auto value=runtime_coefficients(ray.region,ray.local(t),ray.density(t),query.includes_emission());
            result.extinction+=value.extinction;result.scattering+=value.scattering;result.absorption+=value.absorption;
            if(query.includes_emission())result.emission+=value.emission;
        });
        if_(query.geometry_failed(),[&] {
            result.extinction=runtime_geometry_nan3();result.scattering=runtime_geometry_nan3();
            result.absorption=runtime_geometry_nan3();if(query.includes_emission())result.emission=runtime_geometry_nan3();
        });return result;
    }
    Float3 scattering(F t) {
        if(statistics)statistics->extinction_queries+=1u;
        Float3 result=runes::float3{};
        query.for_each_active(t,[&](const RuntimeRayRegionGeometry &ray){result+=runtime_scattering(ray.region,ray.local(t),ray.density(t));});
        if_(query.geometry_failed(),[&]{result=runtime_geometry_nan3();});
        return result;
    }
    Float3 heterogeneous_extinction(F t) {
        if(statistics)statistics->extinction_queries+=1u;
        Float3 result=runes::float3{};
        query.for_each_active(t,[&](const RuntimeRayRegionGeometry &ray) {
            runtime_if_region_capability(ray.region,volume_table::Grid|volume_table::ExtinctionVarying,
                [&]{result+=runtime_extinction(ray.region,ray.local(t),ray.density(t));});
        });if_(query.geometry_failed(),[&]{result=runtime_geometry_nan3();});return result;
    }
    Float3 grid_emission(F t) {
        if(statistics)statistics->emission_queries+=1u;
        Float3 result=runes::float3{};
        query.for_each_active(t,[&](const RuntimeRayRegionGeometry &ray) {
            if(ray.region.tables.recording.may_have_region(volume_table::Grid|volume_table::EmissionVarying)&&
               ray.region.tables.recording.may_have_region(volume_table::Emissive))
            if_(ray.region.has(volume_table::Grid|volume_table::EmissionVarying)&ray.region.has(volume_table::Emissive),[&] {
                const auto density=ray.density(t);const auto local=ray.local(t);
                const auto absorption=runtime_absorption(ray.region,local,density);
                result+=runtime_emission_from_absorption(ray.region,local,density,absorption);
            });
        });if_(query.geometry_failed(),[&]{result=runtime_geometry_nan3();});return result;
    }
};
class RuntimeWalker {
    RuntimeMediumRayQuery query_;
    RuntimeTraversalCursor cursor_;
  public:
    RuntimeWalker(const GpuVolumeTables &tables,const GpuVolumeAggregate &aggregate,V3 o,V3 d,F limit,U medium=UInt{0u},
                  bool emission=false,TrackingStatistics *statistics=nullptr,bool control=true,bool trilinear=false)
        :query_(tables,aggregate,o,d,limit,medium,emission,trilinear),cursor_(query_,statistics,control) {}
    const RuntimeMediumRayQuery &query()const{return query_;}
    void reset(){cursor_.reset();}Interval interval(F t,F end,bool control=true){return cursor_.interval(t,end,control);}
    Coefficients coefficients(F t){return cursor_.coefficients(t);}Float3 scattering(F t){return cursor_.scattering(t);}
    Float3 heterogeneous_extinction(F t){return cursor_.heterogeneous_extinction(t);}Float3 grid_emission(F t){return cursor_.grid_emission(t);}
};
} // namespace sowilo::gpu::volume
