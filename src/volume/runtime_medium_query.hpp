#pragma once
#include "volume/runtime_material.hpp"
#include "volume/aggregate.hpp"
#include "volume/ray_query_types.hpp"
#include <limits>
#include <memory>

namespace sowilo::gpu::volume {
inline constexpr unsigned runtime_active_capacity=64;
inline Float runtime_geometry_nan() {return Float{std::numeric_limits<float>::quiet_NaN()};}
inline Float3 runtime_geometry_nan3() {return splat(runtime_geometry_nan());}
struct RuntimeRayRegionGeometry {
    TableRegion region;
    Float3 origin,direction;
    Float enter=0.f,exit;
    Bool intersects=true;
    Bool geometry_failed=false;
    bool point_query{};
    const RuntimeDensityCacheView *density_cache{};
    RuntimeRayRegionGeometry(const TableRegion &r,V3 o,V3 d,F limit,U medium=UInt{0u},bool point=false)
        :region(r),origin(r.to_local(o)),direction(r.to_local(d,false)),exit(limit),point_query(point) {
        geometry_failed=!finite3(origin)|!finite3(direction)|!isfinite(limit);
        intersects=((region.medium_id==0u)|(region.medium_id==medium))&!geometry_failed;
        if_( !geometry_failed&!region.has(volume_table::Unbounded),[&] {
            const auto lo=xyz(region.value(3)),hi=xyz(region.value(4));
            if(point_query) intersects=intersects&table_contains(lo,hi,origin);
            else {
                auto axis=[&](F p,F w,F lower,F upper) {
                    if_else(w==0.f,[&]{intersects=intersects&(p>=lower)&(p<=upper);},[&] {
                        const auto lo=lower-p,hi=upper-p;
                        // Finite transformed inputs can still overflow the
                        // boundary subtraction and silently extend a slab.
                        // Infinite quotients may legitimately lie beyond the
                        // finite ray window; an infinite difference is an
                        // invalid intermediate and must reach numerical status.
                        geometry_failed=geometry_failed|!isfinite(lo)|!isfinite(hi);
                        const auto a=lo/w,b=hi/w;
                        enter=maximum(enter,minimum(a,b));exit=minimum(exit,maximum(a,b));
                    });
                };
                axis(extract<0>(origin),extract<0>(direction),extract<0>(lo),extract<0>(hi));
                axis(extract<1>(origin),extract<1>(direction),extract<1>(lo),extract<1>(hi));
                axis(extract<2>(origin),extract<2>(direction),extract<2>(lo),extract<2>(hi));
            }
        });
        intersects=intersects&!geometry_failed;
        if(!point_query) intersects=intersects&(exit>enter);
    }
    RuntimeRayRegionGeometry(const TableRegion &r,V3 o,V3 d,F begin,F end,bool point)
        :region(r),origin(o),direction(d),enter(begin),exit(end),point_query(point) {
        geometry_failed=!finite3(origin)|!finite3(direction);
        intersects=!geometry_failed;
    }
    Bool active(F t) const {
        if(point_query) return intersects;
        return intersects&(t>=enter)&(t<exit);
    }
    Float3 local(F t) const {return origin+scale(direction,t);}
    Float density(F t, UInt *root_searches = nullptr) const {
        Float value=0.f;
        if_else(geometry_failed,[&]{value=runtime_geometry_nan();},[&] {
            if_(active(t),[&] {
                const auto p=local(t);
                if_else(finite3(p),[&]{value=runtime_density(region,p,density_cache,root_searches);},[&]{value=runtime_geometry_nan();});
            });
        });return value;
    }
};

// Traverse a ray window in the original ray parameterization. A point on a ray
// is selected by its distance, never by reconstructing a lossy world position.
// The narrowed interval is also used at every BVH branch, so off-point regions
// are pruned before their field/density/region metadata is consulted.
template<class Visitor>
void visit_runtime_aggregate_window(const GpuVolumeAggregate &aggregate,V3 origin,V3 direction,F lower,F upper,
                                    U medium,bool active_only,Visitor &&visitor,
                                    UInt *bounds_tests=nullptr,UInt *leaf_visits=nullptr,const Float *nearest=nullptr) {
    visit_aggregate_ray(aggregate,origin,direction,active_only?lower:upper,medium,
                        std::forward<Visitor>(visitor),bounds_tests,leaf_visits,lower,nearest);
}
template<class Visitor>
void visit_runtime_ray_regions(const GpuVolumeTables &tables,const GpuVolumeAggregate &aggregate,V3 o,V3 d,F limit,
                                U medium,Visitor &&visitor) {
    visit_runtime_aggregate_window(aggregate,o,d,Float{0.f},limit,medium,false,[&](UInt id,F,F) {
        RuntimeRayRegionGeometry ray(TableRegion{tables,id},o,d,limit,medium);
        if_(ray.intersects,[&]{visitor(ray);});
    });
}
template<class Visitor>
void visit_runtime_ray_point(const GpuVolumeTables &tables,const GpuVolumeAggregate &aggregate,V3 origin,V3 direction,
                             F limit,F distance,U medium,Visitor &&visitor) {
    visit_aggregate_ray(aggregate,origin,direction,distance,medium,[&](UInt id,F,F) {
        RuntimeRayRegionGeometry ray(TableRegion{tables,id},origin,direction,limit,medium);
        if_(ray.active(distance),[&]{visitor(ray);});
    },nullptr,nullptr,distance);
}
template<class Visitor>
void visit_runtime_point_regions(const GpuVolumeTables &tables,const GpuVolumeAggregate &aggregate,V3 position,U medium,
                                Visitor &&visitor) {
    visit_aggregate_point(aggregate,position,medium,[&](UInt id) {
        RuntimeRayRegionGeometry ray(TableRegion{tables,id},position,Float3{runes::float3{}},Float{0.f},medium,true);
        if_(ray.intersects,[&]{visitor(ray);});
    });
}

class RuntimeMediumRayQuery {
    const GpuVolumeTables &tables_;
    const GpuVolumeAggregate &aggregate_;
    Float3 origin_,direction_;
    Float limit_;
    UInt medium_;
    bool include_emission_,trilinear_,point_query_{};
    RuntimePrivateArray<std::uint32_t> cached_ids;
    RuntimePrivateArray<runes::float3> cached_origins,cached_directions;
    RuntimePrivateArray<runes::float2> cached_ranges;
    mutable std::array<std::unique_ptr<RuntimePrivateArray<runes::uint4>>,3> density_levels;
    mutable UInt count=0u;
    mutable Bool ready=false,overflow=false;
    mutable Bool geometry_failed_=false;
    mutable Float cached_distance=0.f;
    mutable Float cached_end=0.f;
    mutable Bool cached_window_safe=true;
    mutable Bool entry_ready=false;
    mutable Float entry_begin=0.f,entry_end=0.f,entry_limit=0.f,entry_next=0.f;
    void extend_cache_window() const {
        if_(!point_query_ & ready & !overflow & cached_window_safe & entry_ready &
            (cached_distance>=entry_begin) & (cached_distance<entry_end),[&] {
            cached_end=entry_end;
            for_(count,[&](UInt i){cached_end=minimum(cached_end,extract<1>(cached_ranges.read(i)));});
        });
    }
    Bool contributes(const TableRegion &region) const {
        Bool result=maximum_component(region.extinction_upper())>0.f;
        if(include_emission_)result=result|region.has(volume_table::Emissive);
        return result;
    }
    template<class Visitor>
    void stream_active(F t,Visitor &&visitor,UInt *bounds_tests=nullptr,UInt *leaf_visits=nullptr,
                       Bool *window_safe=nullptr) const {
        if_(!geometry_failed_,[&] {
            visit_runtime_aggregate_window(aggregate_,origin_,direction_,t,limit_,medium_,true,[&](UInt id,F,F) {
                RuntimeRayRegionGeometry ray(TableRegion{tables_,id},origin_,direction_,limit_,medium_,point_query_);
                // A failed transformed frame can make intersects false. Record
                // it before elision; an off-ray BVH leaf is never consulted.
                geometry_failed_=geometry_failed_|ray.geometry_failed;
                if_(ray.active(t),[&] {
                    geometry_failed_=geometry_failed_|!finite3(ray.local(t));
                    const auto contributes_here=contributes(ray.region);
                    // Elided source-only frames still participate in numerical
                    // status. Their local(t) must be checked at every new point.
                    if(window_safe)if_(!contributes_here,[&]{*window_safe=false;});
                    if_(!geometry_failed_&contributes_here,[&]{visitor(ray);});
                });
            },bounds_tests,leaf_visits);
        });
    }
    void refresh(F t,UInt *bounds_tests,UInt *leaf_visits) const {
        const auto in_window=!overflow & (t>=cached_distance) & (t<cached_end);
        if_(!ready|((t!=cached_distance)&!in_window),[&] {
            count=0u;overflow=false;cached_distance=t;cached_end=t;cached_window_safe=true;
            stream_active(t,[&](const RuntimeRayRegionGeometry &ray) {
                if_else(count<runtime_active_capacity,[&] {
                    // Stable ID insertion order preserves overlapping sums
                    // independent of tree leaf order for the cached route.
                    UInt slot=count;
                    while_([&]{return slot>0u;},[&] {
                        const auto previous=slot-1u;
                        if_else(cached_ids.read(previous)>ray.region.id,[&] {
                            cached_ids.write(slot,cached_ids.read(previous));
                            cached_origins.write(slot,cached_origins.read(previous));
                            cached_directions.write(slot,cached_directions.read(previous));
                            cached_ranges.write(slot,cached_ranges.read(previous));slot-=1u;
                        },[&]{break_();});
                    });
                    cached_ids.write(slot,ray.region.id);cached_origins.write(slot,ray.origin);cached_directions.write(slot,ray.direction);
                    cached_ranges.write(slot,make_float2(ray.enter,ray.exit));count+=1u;
                },[&]{overflow=true;});
            },bounds_tests,leaf_visits,&cached_window_safe);
            if(density_levels[0]) for_(count,[&](UInt i) {
                for(unsigned level=0;level<3;++level)density_levels[level]->write(i,runes::uint4{});
            });
            ready=true;
            extend_cache_window();
        });
    }
  public:
    RuntimeMediumRayQuery(const GpuVolumeTables &tables,const GpuVolumeAggregate &aggregate,V3 o,V3 d,F limit,
                         U medium=UInt{0u},bool emission=false,bool trilinear=false)
        :tables_(tables),aggregate_(aggregate),origin_(o),direction_(d),limit_(limit),medium_(medium),
         include_emission_(emission),trilinear_(trilinear),cached_ids(runtime_region_storage_capacity(tables.recording.region_count)),
         cached_origins(runtime_region_storage_capacity(tables.recording.region_count)),
         cached_directions(runtime_region_storage_capacity(tables.recording.region_count)),
         cached_ranges(runtime_region_storage_capacity(tables.recording.region_count)) {
        geometry_failed_=!finite3(origin_)|!finite3(direction_)|!isfinite(limit_)|(limit_<0.f);
    }
    RuntimeMediumRayQuery(const GpuVolumeTables &tables,const GpuVolumeAggregate &aggregate,V3 position,
                         U medium=UInt{0u},bool emission=false,bool trilinear=false)
        :tables_(tables),aggregate_(aggregate),origin_(position),direction_(runes::float3{}),limit_(0.f),medium_(medium),
         include_emission_(emission),trilinear_(trilinear),point_query_(true),cached_ids(runtime_region_storage_capacity(tables.recording.region_count)),
         cached_origins(runtime_region_storage_capacity(tables.recording.region_count)),
         cached_directions(runtime_region_storage_capacity(tables.recording.region_count)),
         cached_ranges(runtime_region_storage_capacity(tables.recording.region_count)) {
        geometry_failed_=!finite3(origin_);
    }
    const Float3 &origin() const {return origin_;}const Float3 &direction() const {return direction_;}
    const Float &limit() const {return limit_;}const UInt &medium() const {return medium_;}
    bool includes_emission() const {return include_emission_;}bool trilinear() const {return trilinear_;}
    Bool cache_overflow() const {return overflow;}UInt cached_count() const {return count;}
    Bool geometry_failed() const {return geometry_failed_;}
    // Only transport cursors request persistent density state. Event-local
    // phase/support queries retain their original storage and short-lived reader.
    void enable_density_cache() const {
        if(!point_query_&&!density_levels[0]&&tables_.recording.may_have_region(volume_table::Grid)) {
            const auto capacity=runtime_region_storage_capacity(tables_.recording.region_count);
            for(auto &level:density_levels)level=std::make_unique<RuntimePrivateArray<runes::uint4>>(capacity);
            // A cursor may be attached after a geometry-only query filled slots.
            ready=false;
        }
    }
    void reset() const {ready=false;overflow=false;count=0u;entry_ready=false;}
    template<class Visitor>
    void for_each_active(F t,Visitor &&visitor,UInt *bounds_tests=nullptr,UInt *leaf_visits=nullptr) const {
        geometry_failed_=geometry_failed_|!isfinite(t);
        refresh(t,bounds_tests,leaf_visits);
        auto cached=[&] {
            if_(!geometry_failed_,[&] {for_(count,[&](UInt i) {
                const auto range=cached_ranges.read(i);
                RuntimeRayRegionGeometry ray(TableRegion{tables_,cached_ids.read(i)},cached_origins.read(i),cached_directions.read(i),
                                              extract<0>(range),extract<1>(range),point_query_);
                RuntimeDensityCacheView density{{density_levels[0].get(),density_levels[1].get(),density_levels[2].get()},i};
                if(density_levels[0])ray.density_cache=&density;
                geometry_failed_=geometry_failed_|ray.geometry_failed|!finite3(ray.local(t));
                if_(!geometry_failed_,[&]{visitor(ray);});
            });});
        };
        if(tables_.recording.may_overflow_region_cache)
            if_else(overflow,[&]{stream_active(t,visitor,bounds_tests,leaf_visits);},cached);
        else cached();
    }
    template<class Visitor>void for_each_intersecting(Visitor &&visitor) const {
        if_(!geometry_failed_,[&] {
            visit_runtime_aggregate_window(aggregate_,origin_,direction_,Float{0.f},limit_,medium_,false,[&](UInt id,F,F) {
                RuntimeRayRegionGeometry ray(TableRegion{tables_,id},origin_,direction_,limit_,medium_,point_query_);
                geometry_failed_=geometry_failed_|ray.geometry_failed;
                if_(!geometry_failed_&ray.intersects&contributes(ray.region),[&]{visitor(ray);});
            });
        });
    }
    Float next_entry(F t,F limit,UInt *bounds_tests=nullptr,UInt *leaf_visits=nullptr) const {
        Float result=limit;
        geometry_failed_=geometry_failed_|!isfinite(t)|!isfinite(limit);
        if_(!geometry_failed_,[&] {
            // The original closest-entry traversal certifies this ray window.
            // Reuse only its covered range; a larger limit or a backwards query
            // before entry_begin performs the original traversal again.
            if_else(entry_ready&(t>=entry_begin)&(t<entry_end)&(limit<=entry_limit),[&] {
                result=minimum(result,entry_next);
            },[&] {
            // Expanding a previously certified limit need not discard its
            // earlier prefix: the old and new no-entry intervals overlap at t.
            Float certified_begin=t;
            Float certified_end=limit;
            if_(entry_ready&(t>=entry_begin)&(t<entry_end),[&]{certified_begin=entry_begin;});
            visit_runtime_aggregate_window(aggregate_,origin_,direction_,t,result,medium_,false,[&](UInt id,F,F) {
                RuntimeRayRegionGeometry ray(TableRegion{tables_,id},origin_,direction_,limit_,medium_,point_query_);
                geometry_failed_=geometry_failed_|ray.geometry_failed;
                // Cache certificates stop at every geometric entry, including
                // source-only frames elided by an extinction-only query. The
                // tracker still receives its original contributing entry.
                if_(!geometry_failed_&ray.intersects&(ray.enter>t),[&]{certified_end=minimum(certified_end,ray.enter);});
                if_(!geometry_failed_&ray.intersects&contributes(ray.region)&(ray.enter>t),[&]{result=minimum(result,ray.enter);});
            },bounds_tests,leaf_visits,&result);
            entry_begin=certified_begin;entry_end=minimum(certified_end,result);
            entry_limit=limit;entry_next=result;entry_ready=true;
            });
            extend_cache_window();
        });
        if_(geometry_failed_,[&]{result=runtime_geometry_nan();});
        return result;
    }
    ScatteringSupport scattering_support() const {
        ScatteringSupport result;result.begin=limit_;
        for_each_intersecting([&](const RuntimeRayRegionGeometry &ray) {
            if_(ray.region.has(volume_table::ScatteringSupport),[&] {
                result.valid=true;result.begin=minimum(result.begin,ray.enter);result.end=maximum(result.end,ray.exit);
            });
        });
        if_(!result.valid,[&]{result.begin=0.f;});
        if_(geometry_failed_,[&]{result.begin=runtime_geometry_nan();result.end=runtime_geometry_nan();});return result;
    }
};
} // namespace sowilo::gpu::volume
