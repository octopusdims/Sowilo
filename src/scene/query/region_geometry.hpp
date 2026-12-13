#pragma once
#include "core/shader.hpp"
#include "core/numerical_diagnostics.hpp"
#include "medium/density_runtime.hpp"
#include "scene/aggregate.hpp"
#include "scene/volume_tables.hpp"
#include <limits>
#include <utility>

namespace sowilo::dsl::volume {
inline Float runtime_geometry_nan() { return Float{std::numeric_limits<float>::quiet_NaN()}; }
inline Float3 runtime_geometry_nan3() { return Float3{runtime_geometry_nan()}; }
struct RuntimeRayRegionGeometry {
    TableRegion region;
    Float3 origin, direction;
    Var<float> enter = 0.f, exit;
    Var<bool> intersects = true;
    Var<bool> geometry_failed = false;
    bool point_query{};
    const RuntimeDensityCacheView *density_cache{};
    RuntimeRayRegionGeometry(const TableRegion &r, Float3 o, Float3 d, Float limit, UInt medium = UInt{0u},
                             bool point = false)
        : region(r), origin(r.to_local(o)), direction(r.to_local(d, false)), exit(limit), point_query(point) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed, any(!finite3(origin), !finite3(direction), !isfinite(limit)));
        intersects = all(any(region.record.medium_id == 0u, region.record.medium_id == medium), !geometry_failed);
        $if (all(!geometry_failed, !region.has(volume_table::Unbounded))) {
            const auto lo = region.medium.support_lower, hi = region.medium.support_upper;
            if (point_query)
                intersects = all(intersects, table_contains(lo, hi, origin));
            else {
                auto axis = [&](Float p, Float w, Float lower, Float upper) {
                    $if (w == 0.f) {
                        intersects = all(intersects, p >= lower, p <= upper);
                    } $else {
                        const auto lo = lower - p, hi = upper - p;
                        // Finite transformed inputs can still overflow the
                        // boundary subtraction and silently extend a slab.
                        // Infinite quotients may legitimately lie beyond the
                        // finite ray window; an infinite difference is an
                        // invalid intermediate and must reach numerical status.
                        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed, any(!isfinite(lo), !isfinite(hi)));
                        const auto a = lo / w, b = hi / w;
                        enter = maximum(enter, minimum(a, b));
                        exit = minimum(exit, maximum(a, b));
                    };
                };
                axis(origin.x, direction.x, lo.x, hi.x);
                axis(origin.y, direction.y, lo.y, hi.y);
                axis(origin.z, direction.z, lo.z, hi.z);
            }
        };
        intersects = all(intersects, !geometry_failed);
        if (!point_query) intersects = all(intersects, exit > enter);
    }
    RuntimeRayRegionGeometry(const TableRegion &r, Float3 o, Float3 d, Float begin, Float end, bool point)
        : region(r), origin(o), direction(d), enter(begin), exit(end), point_query(point) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed, any(!finite3(origin), !finite3(direction)));
        intersects = !geometry_failed;
    }
    Bool active(Float t) const {
        if (point_query) return intersects;
        return all(intersects, t >= enter, t < exit);
    }
    Float3 local(Float t) const { return origin + direction * t; }
    Float density(Float t, Var<std::uint32_t> *root_searches = nullptr) const {
        Var value = 0.f;
        $if (geometry_failed) {
            value = runtime_geometry_nan();
        } $else {
            $if (active(t)) {
                const auto p = local(t);
                $if (numerical_checks ? finite3(p) : Bool{true}) {
                    value = runtime_density(region, p, density_cache, root_searches);
                } $else {
                    value = runtime_geometry_nan();
                };
            };
        };
        return value;
    }
};

// Traverse a ray window in the original ray parameterization. A point on a ray
// is selected by its distance, never by reconstructing a lossy world position.
// The narrowed interval is also used at every BVH branch, so off-point regions
// are pruned before their field/density/region metadata is consulted.
template <class Visitor>
void visit_runtime_aggregate_window(const VolumeAggregateResources &aggregate, Float3 origin, Float3 direction,
                                    Float lower, Float upper, UInt medium, bool active_only, Visitor &&visitor,
                                    Var<std::uint32_t> *bounds_tests = nullptr,
                                    Var<std::uint32_t> *leaf_visits = nullptr, const Var<float> *nearest = nullptr) {
    visit_aggregate_ray(aggregate, origin, direction, active_only ? lower : upper, medium,
                        std::forward<Visitor>(visitor), bounds_tests, leaf_visits, lower, nearest);
}
template <class Visitor>
void visit_runtime_ray_regions(const VolumeTables &tables, const VolumeAggregateResources &aggregate, Float3 o,
                               Float3 d, Float limit, UInt medium, Visitor &&visitor) {
    visit_runtime_aggregate_window(aggregate, o, d, Float{0.f}, limit, medium, false, [&](UInt id, Float, Float) {
        RuntimeRayRegionGeometry ray(TableRegion{tables, id}, o, d, limit, medium);
        $if (ray.intersects) {
            visitor(ray);
        };
    });
}
template <class Visitor>
void visit_runtime_ray_point(const VolumeTables &tables, const VolumeAggregateResources &aggregate, Float3 origin,
                             Float3 direction, Float limit, Float distance, UInt medium, Visitor &&visitor) {
    visit_aggregate_ray(
        aggregate, origin, direction, distance, medium,
        [&](UInt id, Float, Float) {
            RuntimeRayRegionGeometry ray(TableRegion{tables, id}, origin, direction, limit, medium);
            $if (ray.active(distance)) {
                visitor(ray);
            };
        },
        nullptr, nullptr, distance);
}
template <class Visitor>
void visit_runtime_point_regions(const VolumeTables &tables, const VolumeAggregateResources &aggregate, Float3 position,
                                 UInt medium, Visitor &&visitor) {
    visit_aggregate_point(aggregate, position, medium, [&](UInt id) {
        RuntimeRayRegionGeometry ray(TableRegion{tables, id}, position, Float3{runes::float3{}}, Float{0.f}, medium,
                                     true);
        $if (ray.intersects) {
            visitor(ray);
        };
    });
}

} // namespace sowilo::dsl::volume
