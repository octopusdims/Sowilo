#pragma once
#include "core/numerical_diagnostics.hpp"
#include "medium/density_runtime.hpp"
#include "scene/aggregate.hpp"
#include "scene/volume_tables.hpp"
#include <limits>
#include <utility>

namespace sowilo::dsl::volume {
inline Float runtime_geometry_nan() { return Float{std::numeric_limits<float>::quiet_NaN()}; }
inline Float3 runtime_geometry_nan3() { return splat(runtime_geometry_nan()); }
struct RuntimeRayRegionGeometry {
    TableRegion region;
    Float3 origin, direction;
    Var<float> enter = 0.f, exit;
    Var<bool> intersects = true;
    Var<bool> geometry_failed = false;
    bool point_query{};
    const RuntimeDensityCacheView *density_cache{};
    RuntimeRayRegionGeometry(const TableRegion &r, V3 o, V3 d, F limit, U medium = UInt{0u}, bool point = false)
        : region(r), origin(r.to_local(o)), direction(r.to_local(d, false)), exit(limit), point_query(point) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed, !finite3(origin) | !finite3(direction) | !isfinite(limit));
        intersects.store(((region.record.medium_id == 0u) | (region.record.medium_id == medium)) &
                         !geometry_failed.load());
        if_(!geometry_failed.load() & !region.has(volume_table::Unbounded), [&] {
            const auto lo = region.medium.support_lower, hi = region.medium.support_upper;
            if (point_query)
                intersects.store(intersects.load() & table_contains(lo, hi, origin));
            else {
                auto axis = [&](F p, F w, F lower, F upper) {
                    if_else(
                        w == 0.f, [&] { intersects.store(intersects.load() & (p >= lower) & (p <= upper)); },
                        [&] {
                            const auto lo = lower - p, hi = upper - p;
                            // Finite transformed inputs can still overflow the
                            // boundary subtraction and silently extend a slab.
                            // Infinite quotients may legitimately lie beyond the
                            // finite ray window; an infinite difference is an
                            // invalid intermediate and must reach numerical status.
                            SOWILO_NUMERICAL_FAILURE_IF(geometry_failed, !isfinite(lo) | !isfinite(hi));
                            const auto a = lo / w, b = hi / w;
                            enter.store(maximum(enter.load(), minimum(a, b)));
                            exit.store(minimum(exit.load(), maximum(a, b)));
                        });
                };
                axis(extract<0>(origin), extract<0>(direction), extract<0>(lo), extract<0>(hi));
                axis(extract<1>(origin), extract<1>(direction), extract<1>(lo), extract<1>(hi));
                axis(extract<2>(origin), extract<2>(direction), extract<2>(lo), extract<2>(hi));
            }
        });
        intersects.store(intersects.load() & !geometry_failed.load());
        if (!point_query) intersects.store(intersects.load() & (exit.load() > enter.load()));
    }
    RuntimeRayRegionGeometry(const TableRegion &r, V3 o, V3 d, F begin, F end, bool point)
        : region(r), origin(o), direction(d), enter(begin), exit(end), point_query(point) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed, !finite3(origin) | !finite3(direction));
        intersects.store(!geometry_failed.load());
    }
    Bool active(F t) const {
        if (point_query) return intersects.load();
        return intersects.load() & (t >= enter.load()) & (t < exit.load());
    }
    Float3 local(F t) const { return origin + scale(direction, t); }
    Float density(F t, Var<std::uint32_t> *root_searches = nullptr) const {
        Var<float> value = 0.f;
        if_else(
            geometry_failed.load(), [&] { value.store(runtime_geometry_nan()); },
            [&] {
                if_(active(t), [&] {
                    const auto p = local(t);
                    if_else(
                        numerical_checks ? finite3(p) : Bool{true},
                        [&] { value.store(runtime_density(region, p, density_cache, root_searches)); },
                        [&] { value.store(runtime_geometry_nan()); });
                });
            });
        return value.load();
    }
};

// Traverse a ray window in the original ray parameterization. A point on a ray
// is selected by its distance, never by reconstructing a lossy world position.
// The narrowed interval is also used at every BVH branch, so off-point regions
// are pruned before their field/density/region metadata is consulted.
template <class Visitor>
void visit_runtime_aggregate_window(const VolumeAggregateResources &aggregate, V3 origin, V3 direction, F lower,
                                    F upper, U medium, bool active_only, Visitor &&visitor,
                                    Var<std::uint32_t> *bounds_tests = nullptr,
                                    Var<std::uint32_t> *leaf_visits = nullptr, const Var<float> *nearest = nullptr) {
    visit_aggregate_ray(aggregate, origin, direction, active_only ? lower : upper, medium,
                        std::forward<Visitor>(visitor), bounds_tests, leaf_visits, lower, nearest);
}
template <class Visitor>
void visit_runtime_ray_regions(const VolumeTables &tables, const VolumeAggregateResources &aggregate, V3 o, V3 d,
                               F limit, U medium, Visitor &&visitor) {
    visit_runtime_aggregate_window(aggregate, o, d, Float{0.f}, limit, medium, false, [&](UInt id, F, F) {
        RuntimeRayRegionGeometry ray(TableRegion{tables, id}, o, d, limit, medium);
        if_(ray.intersects.load(), [&] { visitor(ray); });
    });
}
template <class Visitor>
void visit_runtime_ray_point(const VolumeTables &tables, const VolumeAggregateResources &aggregate, V3 origin,
                             V3 direction, F limit, F distance, U medium, Visitor &&visitor) {
    visit_aggregate_ray(
        aggregate, origin, direction, distance, medium,
        [&](UInt id, F, F) {
            RuntimeRayRegionGeometry ray(TableRegion{tables, id}, origin, direction, limit, medium);
            if_(ray.active(distance), [&] { visitor(ray); });
        },
        nullptr, nullptr, distance);
}
template <class Visitor>
void visit_runtime_point_regions(const VolumeTables &tables, const VolumeAggregateResources &aggregate, V3 position,
                                 U medium, Visitor &&visitor) {
    visit_aggregate_point(aggregate, position, medium, [&](UInt id) {
        RuntimeRayRegionGeometry ray(TableRegion{tables, id}, position, Float3{runes::float3{}}, Float{0.f}, medium,
                                     true);
        if_(ray.intersects.load(), [&] { visitor(ray); });
    });
}

} // namespace sowilo::dsl::volume
