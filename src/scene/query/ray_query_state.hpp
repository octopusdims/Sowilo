#pragma once
#include "core/shader.hpp"
#include "scene/query/medium_ray_query.hpp"
#include "scene/query/cache_types.hpp"
#include <optional>
#include <memory>

namespace sowilo::dsl::volume {
inline constexpr unsigned runtime_active_capacity = volume_table::logical_region_limit;

// Mutable active-set, interval certificates and density accessor state. One
// owner per traversal cursor/event; methods cannot mutate a const query.
class RuntimeRayQueryState {
    const VolumeTables &tables_;
    const VolumeAggregateResources &aggregate_;
    const Float3 &origin_, &direction_;
    const Float &limit_;
    const UInt &medium_;
    bool include_emission_, point_query_;
    runes::PrivateArray<CachedMediumRay> cached_rays;
    std::unique_ptr<runes::PrivateArray<NanoAccessorState>> density_states;
    Var<std::uint32_t> count = 0u;
    Var<bool> ready = false, overflow = false;
    Var<bool> geometry_failed_ = false;
    Var<float> cached_distance = 0.f;
    Var<float> cached_end = 0.f;
    Var<bool> cached_window_safe = true;
    Var<bool> entry_ready = false;
    Var<float> entry_begin = 0.f, entry_end = 0.f, entry_limit = 0.f, entry_next = 0.f;
    void extend_cache_window() {
        if (point_query_) return;
        $if (all(ready, !overflow, cached_window_safe, entry_ready, cached_distance >= entry_begin,
                 cached_distance < entry_end)) {
            cached_end = entry_end;
            $for (i, count) {
                cached_end = minimum(cached_end, cached_rays.read(i).exit);
            };
        };
    }
    Bool contributes(const TableRegion &region) const {
        Var result = maximum_component(region.extinction_upper()) > 0.f;
        if (include_emission_) result = any(result, region.has(volume_table::Emissive));
        return result;
    }
    template <class Visitor>
    void stream_active(Float t, Visitor &&visitor, Var<std::uint32_t> *bounds_tests = nullptr,
                       Var<std::uint32_t> *leaf_visits = nullptr, Var<bool> *window_safe = nullptr) {
        $if (!geometry_failed_) {
            visit_runtime_aggregate_window(
                aggregate_, origin_, direction_, t, limit_, medium_, true,
                [&](UInt id, Float, Float) {
                    RuntimeRayRegionGeometry ray(TableRegion{tables_, id}, origin_, direction_, limit_, medium_,
                                                 point_query_);
                    // A failed transformed frame can make intersects false. Record
                    // it before elision; an off-ray BVH leaf is never consulted.
                    SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, ray.geometry_failed);
                    $if (ray.active(t)) {
                        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, !finite3(ray.local(t)));
                        const auto contributes_here = contributes(ray.region);
                        // Elided source-only frames still participate in numerical
                        // status. Their local(t) must be checked at every new point.
                        if constexpr (numerical_checks)
                            if (window_safe)
                                $if (!contributes_here) {
                                    *window_safe = false;
                                };
                        $if (all(!geometry_failed_, contributes_here)) {
                            visitor(ray);
                        };
                    };
                },
                bounds_tests, leaf_visits);
        };
    }
    void insert_cached_ray(const RuntimeRayRegionGeometry &ray) {
        $if (count < runtime_active_capacity) {
            // Stable ID insertion order preserves overlapping sums
            // independent of tree leaf order for the cached route.
            Var slot = def(count);
            $while (slot > 0u) {
                const auto previous = slot - 1u;
                $if (cached_rays.read(previous).region > ray.region.id) {
                    cached_rays.write(slot, cached_rays.read(previous));
                    slot -= 1u;
                } $else {
                    $break;
                };
            };
            cached_rays.write(slot,
                              Value<CachedMediumRay>{ray.region.id, ray.origin, ray.direction, ray.enter, ray.exit});
            count += 1u;
        } $else {
            overflow = true;
        };
    }
    void refresh(Float t, Var<std::uint32_t> *bounds_tests, Var<std::uint32_t> *leaf_visits) {
        const auto in_window = all(!overflow, t >= cached_distance, t < cached_end);
        $if (any(!ready, all(t != cached_distance, !in_window))) {
            count = 0u;
            overflow = false;
            cached_distance = t;
            cached_end = t;
            cached_window_safe = true;
            stream_active(
                t, [&](const RuntimeRayRegionGeometry &ray) { insert_cached_ray(ray); }, bounds_tests, leaf_visits,
                &cached_window_safe);
            if (density_states)
                $for (i, count) {
                    density_states->write(i, NanoAccessorState{});
                };
            ready = true;
            extend_cache_window();
        };
    }

    void search_next_entry(Float t, Float limit, Var<float> &result, Var<std::uint32_t> *bounds_tests,
                           Var<std::uint32_t> *leaf_visits) {
        // Expanding a previously certified limit need not discard its
        // earlier prefix: the old and new no-entry intervals overlap at t.
        Var certified_begin = t;
        Var certified_end = limit;
        $if (all(entry_ready, t >= entry_begin, t < entry_end)) {
            certified_begin = entry_begin;
        };
        visit_runtime_aggregate_window(
            aggregate_, origin_, direction_, t, result, medium_, false,
            [&](UInt id, Float, Float) {
                RuntimeRayRegionGeometry ray(TableRegion{tables_, id}, origin_, direction_, limit_, medium_,
                                             point_query_);
                SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, ray.geometry_failed);
                // Cache certificates stop at every geometric entry, including
                // source-only frames elided by an extinction-only query. The
                // tracker still receives its original contributing entry.
                $if (all(!geometry_failed_, ray.intersects, ray.enter > t)) {
                    certified_end = minimum(certified_end, ray.enter);
                };
                $if (all(!geometry_failed_, ray.intersects, contributes(ray.region), ray.enter > t)) {
                    result = minimum(result, ray.enter);
                };
            },
            bounds_tests, leaf_visits, &result);
        entry_begin = certified_begin;
        entry_end = minimum(certified_end, result);
        entry_limit = limit;
        entry_next = result;
        entry_ready = true;
    }

  public:
    explicit RuntimeRayQueryState(const MediumRayQuery &query, QueryRole role = QueryRole::Transport,
                                  bool cache_density = false)
        : tables_(query.tables()), aggregate_(query.aggregate()), origin_(query.origin()),
          direction_(query.direction()), limit_(query.limit()), medium_(query.medium()),
          include_emission_(role == QueryRole::Transport && query.includes_emission()),
          point_query_(query.is_point_query()), cached_rays(runtime_storage_capacity(tables_.recording.region_count)) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, query.geometry_failed());
        if (cache_density) enable_density_cache();
    }
    RuntimeRayQueryState(MediumRayQuery &&, QueryRole = QueryRole::Transport, bool = false) = delete;
    RuntimeRayQueryState(const MediumRayQuery &&, QueryRole = QueryRole::Transport, bool = false) = delete;
    RuntimeRayQueryState(const RuntimeRayQueryState &) = delete;
    RuntimeRayQueryState &operator=(const RuntimeRayQueryState &) = delete;
    RuntimeRayQueryState(RuntimeRayQueryState &&) = delete;
    RuntimeRayQueryState &operator=(RuntimeRayQueryState &&) = delete;
    Bool cache_overflow() const { return overflow; }
    UInt cached_count() const { return count; }
    Bool geometry_failed() const { return geometry_failed_; }
    // Only traversal cursors request persistent density state. Event-local
    // phase/support queries retain their original storage and short-lived reader.
    void enable_density_cache() {
        if (!point_query_ && !density_states) {
            const auto capacity = runtime_storage_capacity(tables_.recording.region_count);
            density_states = std::make_unique<runes::PrivateArray<NanoAccessorState>>(capacity);
            // A cursor may be attached after a geometry-only query filled slots.
            ready = false;
        }
    }
    // Invalidate acceleration data only. A numerical failure belongs to this
    // cursor's entire physical ray and must survive a backwards query or reset.
    void reset() {
        ready = false;
        overflow = false;
        count = 0u;
        entry_ready = false;
    }
    template <class Visitor>
    void for_each_active(Float t, Visitor &&visitor, Var<std::uint32_t> *bounds_tests = nullptr,
                         Var<std::uint32_t> *leaf_visits = nullptr) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, !isfinite(t));
        refresh(t, bounds_tests, leaf_visits);
        auto cached = [&] {
            $if (!geometry_failed_) {
                $for (i, count) {
                    const auto frame = cached_rays.read(i);
                    RuntimeRayRegionGeometry ray(TableRegion{tables_, frame.region}, frame.origin, frame.direction,
                                                 frame.enter, frame.exit, point_query_);
                    std::optional<RuntimeDensityCacheView> density;
                    if (density_states) {
                        density.emplace((*density_states)[i]);
                        ray.density_cache = &*density;
                    }
                    SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, any(ray.geometry_failed, !finite3(ray.local(t))));
                    $if (!geometry_failed_) {
                        visitor(ray);
                    };
                };
            };
        };
        if (tables_.recording.may_overflow_region_cache)
            $if (overflow) {
                stream_active(t, visitor, bounds_tests, leaf_visits);
            } $else {
                cached();
            };
        else
            cached();
    }
    Float next_entry(Float t, Float limit, Var<std::uint32_t> *bounds_tests = nullptr,
                     Var<std::uint32_t> *leaf_visits = nullptr) {
        Var result = limit;
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, any(!isfinite(t), !isfinite(limit)));
        $if (!geometry_failed_) {
            // The original closest-entry traversal certifies this ray window.
            // Reuse only its covered range; a larger limit or a backwards query
            // before entry_begin performs the original traversal again.
            $if (all(entry_ready, t >= entry_begin, t < entry_end, limit <= entry_limit)) {
                result = minimum(result, entry_next);
            } $else {
                search_next_entry(t, limit, result, bounds_tests, leaf_visits);
            };
            extend_cache_window();
        };
        $if (geometry_failed_) {
            result = runtime_geometry_nan();
        };
        return result;
    }
};
} // namespace sowilo::dsl::volume
