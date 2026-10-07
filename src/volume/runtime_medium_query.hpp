#pragma once
#include "core/numerical_diagnostics.hpp"
#include "volume/runtime_material.hpp"
#include "volume/aggregate.hpp"
#include "volume/ray_query_types.hpp"
#include <limits>
#include <memory>

namespace sowilo::gpu::volume {
inline constexpr unsigned runtime_active_capacity = 64;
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
        intersects.store(((region.medium_id == 0u) | (region.medium_id == medium)) & !geometry_failed.load());
        if_(!geometry_failed.load() & !region.has(volume_table::Unbounded), [&] {
            const auto lo = xyz(region.value(3)), hi = xyz(region.value(4));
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
void visit_runtime_aggregate_window(const GpuVolumeAggregate &aggregate, V3 origin, V3 direction, F lower, F upper,
                                    U medium, bool active_only, Visitor &&visitor,
                                    Var<std::uint32_t> *bounds_tests = nullptr,
                                    Var<std::uint32_t> *leaf_visits = nullptr, const Var<float> *nearest = nullptr) {
    visit_aggregate_ray(aggregate, origin, direction, active_only ? lower : upper, medium,
                        std::forward<Visitor>(visitor), bounds_tests, leaf_visits, lower, nearest);
}
template <class Visitor>
void visit_runtime_ray_regions(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, V3 o, V3 d, F limit,
                               U medium, Visitor &&visitor) {
    visit_runtime_aggregate_window(aggregate, o, d, Float{0.f}, limit, medium, false, [&](UInt id, F, F) {
        RuntimeRayRegionGeometry ray(TableRegion{tables, id}, o, d, limit, medium);
        if_(ray.intersects.load(), [&] { visitor(ray); });
    });
}
template <class Visitor>
void visit_runtime_ray_point(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, V3 origin,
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
void visit_runtime_point_regions(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, V3 position,
                                 U medium, Visitor &&visitor) {
    visit_aggregate_point(aggregate, position, medium, [&](UInt id) {
        RuntimeRayRegionGeometry ray(TableRegion{tables, id}, position, Float3{runes::float3{}}, Float{0.f}, medium,
                                     true);
        if_(ray.intersects.load(), [&] { visitor(ray); });
    });
}

// Query role is fixed while recording a cursor. Extinction-only cursors do
// not prepare scattering proposals or inspect albedo/phase/source properties.
enum class QueryRole { Extinction, Transport };

// Immutable geometry and placement policy for one physical ray. Cursors and
// prepared events own independent RuntimeRayQueryState objects; sharing this
// descriptor never shares caches or numerical failure state.
class RuntimeMediumRayQuery {
    const GpuVolumeTables &tables_;
    const GpuVolumeAggregate &aggregate_;
    Float3 origin_, direction_;
    Float limit_;
    UInt medium_;
    bool include_emission_, trilinear_, point_query_{};
    Var<bool> geometry_failed_ = false;

  public:
    RuntimeMediumRayQuery(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, V3 o, V3 d, F limit,
                          U medium = UInt{0u}, bool emission = false, bool trilinear = false)
        : tables_(tables), aggregate_(aggregate), origin_(o), direction_(d), limit_(limit), medium_(medium),
          include_emission_(emission), trilinear_(trilinear) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, !finite3(o) | !finite3(d) | !isfinite(limit) | (limit < 0.f));
    }
    RuntimeMediumRayQuery(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, V3 position,
                          U medium = UInt{0u}, bool emission = false, bool trilinear = false)
        : tables_(tables), aggregate_(aggregate), origin_(position), direction_(runes::float3{}), limit_(0.f),
          medium_(medium), include_emission_(emission), trilinear_(trilinear), point_query_(true) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, !finite3(position));
    }
    const GpuVolumeTables &tables() const { return tables_; }
    const GpuVolumeAggregate &aggregate() const { return aggregate_; }
    const Float3 &origin() const { return origin_; }
    const Float3 &direction() const { return direction_; }
    const Float &limit() const { return limit_; }
    const UInt &medium() const { return medium_; }
    bool includes_emission() const { return include_emission_; }
    bool trilinear() const { return trilinear_; }
    bool is_point_query() const { return point_query_; }
    Bool geometry_failed() const { return geometry_failed_.load(); }
    ScatteringSupport scattering_support() const {
        ScatteringSupport result;
        result.begin.store(limit_);
        Var<bool> failed = geometry_failed_.load();
        if_(!failed.load(), [&] {
            visit_runtime_aggregate_window(
                aggregate_, origin_, direction_, Float{0.f}, limit_, medium_, false, [&](UInt id, F, F) {
                    RuntimeRayRegionGeometry ray(TableRegion{tables_, id}, origin_, direction_, limit_, medium_,
                                                 point_query_);
                    failed.store(failed.load() | ray.geometry_failed.load());
                    if_(!failed.load() & ray.intersects.load() & ray.region.has(volume_table::ScatteringSupport), [&] {
                        result.valid.store(true);
                        result.begin.store(minimum(result.begin.load(), ray.enter.load()));
                        result.end.store(maximum(result.end.load(), ray.exit.load()));
                    });
                });
        });
        if_(!result.valid.load(), [&] { result.begin.store(0.f); });
        if_(failed.load(), [&] {
            result.begin.store(runtime_geometry_nan());
            result.end.store(runtime_geometry_nan());
        });
        return result;
    }
};

// Mutable active-set, interval certificates and density accessor state. One
// owner per traversal cursor/event; methods cannot mutate a const query.
class RuntimeRayQueryState {
    const GpuVolumeTables &tables_;
    const GpuVolumeAggregate &aggregate_;
    const Float3 &origin_, &direction_;
    const Float &limit_;
    const UInt &medium_;
    bool include_emission_, point_query_;
    RuntimePrivateArray<std::uint32_t> cached_ids;
    RuntimePrivateArray<runes::float3> cached_origins, cached_directions;
    RuntimePrivateArray<runes::float2> cached_ranges;
    std::array<std::unique_ptr<RuntimePrivateArray<runes::uint4>>, 3> density_levels;
    Var<std::uint32_t> count = 0u;
    Var<bool> ready = false, overflow = false;
    Var<bool> geometry_failed_ = false;
    Var<float> cached_distance = 0.f;
    Var<float> cached_end = 0.f;
    Var<bool> cached_window_safe = true;
    Var<bool> entry_ready = false;
    Var<float> entry_begin = 0.f, entry_end = 0.f, entry_limit = 0.f, entry_next = 0.f;
    void extend_cache_window() {
        if_(!point_query_ & ready.load() & !overflow.load() & cached_window_safe.load() & entry_ready.load() &
                (cached_distance.load() >= entry_begin.load()) & (cached_distance.load() < entry_end.load()),
            [&] {
                cached_end.store(entry_end.load());
                for_(count.load(),
                     [&](UInt i) { cached_end.store(minimum(cached_end.load(), extract<1>(cached_ranges.read(i)))); });
            });
    }
    Bool contributes(const TableRegion &region) const {
        Var<bool> result = maximum_component(region.extinction_upper()) > 0.f;
        if (include_emission_) result.store(result.load() | region.has(volume_table::Emissive));
        return result.load();
    }
    template <class Visitor>
    void stream_active(F t, Visitor &&visitor, Var<std::uint32_t> *bounds_tests = nullptr,
                       Var<std::uint32_t> *leaf_visits = nullptr, Var<bool> *window_safe = nullptr) {
        if_(!geometry_failed_.load(), [&] {
            visit_runtime_aggregate_window(
                aggregate_, origin_, direction_, t, limit_, medium_, true,
                [&](UInt id, F, F) {
                    RuntimeRayRegionGeometry ray(TableRegion{tables_, id}, origin_, direction_, limit_, medium_,
                                                 point_query_);
                    // A failed transformed frame can make intersects false. Record
                    // it before elision; an off-ray BVH leaf is never consulted.
                    SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, ray.geometry_failed.load());
                    if_(ray.active(t), [&] {
                        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, !finite3(ray.local(t)));
                        const auto contributes_here = contributes(ray.region);
                        // Elided source-only frames still participate in numerical
                        // status. Their local(t) must be checked at every new point.
                        if constexpr (numerical_checks)
                            if (window_safe) if_(!contributes_here, [&] { window_safe->store(false); });
                        if_(!geometry_failed_.load() & contributes_here, [&] { visitor(ray); });
                    });
                },
                bounds_tests, leaf_visits);
        });
    }
    void refresh(F t, Var<std::uint32_t> *bounds_tests, Var<std::uint32_t> *leaf_visits) {
        const auto in_window = !overflow.load() & (t >= cached_distance.load()) & (t < cached_end.load());
        if_(!ready.load() | ((t != cached_distance.load()) & !in_window), [&] {
            count.store(0u);
            overflow.store(false);
            cached_distance.store(t);
            cached_end.store(t);
            cached_window_safe.store(true);
            stream_active(
                t,
                [&](const RuntimeRayRegionGeometry &ray) {
                    if_else(
                        count.load() < runtime_active_capacity,
                        [&] {
                            // Stable ID insertion order preserves overlapping sums
                            // independent of tree leaf order for the cached route.
                            Var<std::uint32_t> slot = count.load();
                            while_([&] { return slot.load() > 0u; },
                                   [&] {
                                       const auto previous = slot.load() - 1u;
                                       if_else(
                                           cached_ids.read(previous) > ray.region.id,
                                           [&] {
                                               cached_ids.write(slot.load(), cached_ids.read(previous));
                                               cached_origins.write(slot.load(), cached_origins.read(previous));
                                               cached_directions.write(slot.load(), cached_directions.read(previous));
                                               cached_ranges.write(slot.load(), cached_ranges.read(previous));
                                               slot.store(slot.load() - (1u));
                                           },
                                           [&] { break_(); });
                                   });
                            cached_ids.write(slot.load(), ray.region.id);
                            cached_origins.write(slot.load(), ray.origin);
                            cached_directions.write(slot.load(), ray.direction);
                            cached_ranges.write(slot.load(), make_float2(ray.enter.load(), ray.exit.load()));
                            count.store(count.load() + (1u));
                        },
                        [&] { overflow.store(true); });
                },
                bounds_tests, leaf_visits, &cached_window_safe);
            if (density_levels[0])
                for_(count.load(), [&](UInt i) {
                    for (unsigned level = 0; level < 3; ++level) density_levels[level]->write(i, runes::uint4{});
                });
            ready.store(true);
            extend_cache_window();
        });
    }

  public:
    explicit RuntimeRayQueryState(const RuntimeMediumRayQuery &query, QueryRole role = QueryRole::Transport,
                                  bool cache_density = false)
        : tables_(query.tables()), aggregate_(query.aggregate()), origin_(query.origin()),
          direction_(query.direction()), limit_(query.limit()), medium_(query.medium()),
          include_emission_(role == QueryRole::Transport && query.includes_emission()),
          point_query_(query.is_point_query()),
          cached_ids(runtime_region_storage_capacity(tables_.recording.region_count)),
          cached_origins(runtime_region_storage_capacity(tables_.recording.region_count)),
          cached_directions(runtime_region_storage_capacity(tables_.recording.region_count)),
          cached_ranges(runtime_region_storage_capacity(tables_.recording.region_count)) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, query.geometry_failed());
        if (cache_density) enable_density_cache();
    }
    RuntimeRayQueryState(RuntimeMediumRayQuery &&, QueryRole = QueryRole::Transport, bool = false) = delete;
    RuntimeRayQueryState(const RuntimeMediumRayQuery &&, QueryRole = QueryRole::Transport, bool = false) = delete;
    RuntimeRayQueryState(const RuntimeRayQueryState &) = delete;
    RuntimeRayQueryState &operator=(const RuntimeRayQueryState &) = delete;
    RuntimeRayQueryState(RuntimeRayQueryState &&) = delete;
    RuntimeRayQueryState &operator=(RuntimeRayQueryState &&) = delete;
    Bool cache_overflow() const { return overflow.load(); }
    UInt cached_count() const { return count.load(); }
    Bool geometry_failed() const { return geometry_failed_.load(); }
    // Only traversal cursors request persistent density state. Event-local
    // phase/support queries retain their original storage and short-lived reader.
    void enable_density_cache() {
        if (!point_query_ && !density_levels[0] && tables_.recording.may_have_region(volume_table::Grid)) {
            const auto capacity = runtime_region_storage_capacity(tables_.recording.region_count);
            for (auto &level : density_levels) level = std::make_unique<RuntimePrivateArray<runes::uint4>>(capacity);
            // A cursor may be attached after a geometry-only query filled slots.
            ready.store(false);
        }
    }
    // Invalidate acceleration data only. A numerical failure belongs to this
    // cursor's entire physical ray and must survive a backwards query or reset.
    void reset() {
        ready.store(false);
        overflow.store(false);
        count.store(0u);
        entry_ready.store(false);
    }
    template <class Visitor>
    void for_each_active(F t, Visitor &&visitor, Var<std::uint32_t> *bounds_tests = nullptr,
                         Var<std::uint32_t> *leaf_visits = nullptr) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, !isfinite(t));
        refresh(t, bounds_tests, leaf_visits);
        auto cached = [&] {
            if_(!geometry_failed_.load(), [&] {
                for_(count.load(), [&](UInt i) {
                    const auto range = cached_ranges.read(i);
                    RuntimeRayRegionGeometry ray(TableRegion{tables_, cached_ids.read(i)}, cached_origins.read(i),
                                                 cached_directions.read(i), extract<0>(range), extract<1>(range),
                                                 point_query_);
                    RuntimeDensityCacheView density{
                        {density_levels[0].get(), density_levels[1].get(), density_levels[2].get()}, i};
                    if (density_levels[0]) ray.density_cache = &density;
                    SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, ray.geometry_failed.load() | !finite3(ray.local(t)));
                    if_(!geometry_failed_.load(), [&] { visitor(ray); });
                });
            });
        };
        if (tables_.recording.may_overflow_region_cache)
            if_else(overflow.load(), [&] { stream_active(t, visitor, bounds_tests, leaf_visits); }, cached);
        else
            cached();
    }
    Float next_entry(F t, F limit, Var<std::uint32_t> *bounds_tests = nullptr,
                     Var<std::uint32_t> *leaf_visits = nullptr) {
        Var<float> result = limit;
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, !isfinite(t) | !isfinite(limit));
        if_(!geometry_failed_.load(), [&] {
            // The original closest-entry traversal certifies this ray window.
            // Reuse only its covered range; a larger limit or a backwards query
            // before entry_begin performs the original traversal again.
            if_else(
                entry_ready.load() & (t >= entry_begin.load()) & (t < entry_end.load()) & (limit <= entry_limit.load()),
                [&] { result.store(minimum(result.load(), entry_next.load())); },
                [&] {
                    // Expanding a previously certified limit need not discard its
                    // earlier prefix: the old and new no-entry intervals overlap at t.
                    Var<float> certified_begin = t;
                    Var<float> certified_end = limit;
                    if_(entry_ready.load() & (t >= entry_begin.load()) & (t < entry_end.load()),
                        [&] { certified_begin.store(entry_begin.load()); });
                    visit_runtime_aggregate_window(
                        aggregate_, origin_, direction_, t, result.load(), medium_, false,
                        [&](UInt id, F, F) {
                            RuntimeRayRegionGeometry ray(TableRegion{tables_, id}, origin_, direction_, limit_, medium_,
                                                         point_query_);
                            SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, ray.geometry_failed.load());
                            // Cache certificates stop at every geometric entry, including
                            // source-only frames elided by an extinction-only query. The
                            // tracker still receives its original contributing entry.
                            if_(!geometry_failed_.load() & ray.intersects.load() & (ray.enter.load() > t),
                                [&] { certified_end.store(minimum(certified_end.load(), ray.enter.load())); });
                            if_(!geometry_failed_.load() & ray.intersects.load() & contributes(ray.region) &
                                    (ray.enter.load() > t),
                                [&] { result.store(minimum(result.load(), ray.enter.load())); });
                        },
                        bounds_tests, leaf_visits, &result);
                    entry_begin.store(certified_begin.load());
                    entry_end.store(minimum(certified_end.load(), result.load()));
                    entry_limit.store(limit);
                    entry_next.store(result.load());
                    entry_ready.store(true);
                });
            extend_cache_window();
        });
        if_(geometry_failed_.load(), [&] { result.store(runtime_geometry_nan()); });
        return result.load();
    }
};
} // namespace sowilo::gpu::volume
