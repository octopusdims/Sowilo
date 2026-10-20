#pragma once
#include "scene/query/traversal_cursor.hpp"
#include "medium/control_cell.hpp"
#include "medium/interval_bounds.hpp"
#include "transport/interval.hpp"
#include "transport/interval_control.hpp"

namespace sowilo::dsl::volume {
// Estimator rates and proposal support are assembled over the scene cursor.
class TrackingCursor : public MediumTraversalCursor {
    void accumulate_grid_interval(const RuntimeRayRegionGeometry &ray, F t, Interval &result) const {
        const auto &v = ray.region;
        result.heterogeneous.store(true);
        note_grid_variation(v, role_ == QueryRole::Transport, includes_emission(), result);
        const auto cell = runtime_control_cell(ray.region.local_medium(), ray.origin, ray.direction, t);
        auto axis = [&](F o, F d, F lo, F hi) {
            const auto next = maximum(next_float_up(t), 0x1p-126f);
            if_(d > 0.f, [&] { result.end.store(minimum(result.end.load(), maximum(next, (hi - o) / d))); });
            if_(d < 0.f, [&] { result.end.store(minimum(result.end.load(), maximum(next, (lo - o) / d))); });
        };
        axis(extract<0>(ray.origin), extract<0>(ray.direction), extract<0>(cell.lower.load()),
             extract<0>(cell.upper.load()));
        axis(extract<1>(ray.origin), extract<1>(ray.direction), extract<1>(cell.lower.load()),
             extract<1>(cell.upper.load()));
        axis(extract<2>(ray.origin), extract<2>(ray.direction), extract<2>(cell.lower.load()),
             extract<2>(cell.upper.load()));
        const auto hi = v.cell_value(cell.index.load(), volume_table::cell_extinction_upper);
        const auto lo = v.cell_value(cell.index.load(), volume_table::cell_extinction_lower);
        const auto mean = v.cell_value(cell.index.load(), volume_table::cell_extinction_mean);
        accumulate_grid_scattering_guide(v, hi, mean, role_ == QueryRole::Transport, result);
        accumulate_grid_source_bound(v, hi, includes_emission(), result);
        add_grid_extinction_bounds(result, hi, lo, mean);
        accumulate_grid_residual_control(v, cell, result);
        Var<float> rate = maximum_component(xyz(hi));
        raise_extinction_majorant(result, rate);
        if (includes_emission()) {
            const auto emission_rate = extract<3>(v.support_max());
            if_((emission_rate > 0.f) & (extract<3>(hi) > 0.f) & (rate.load() == 0.f),
                [&] { rate.store(emission_rate); });
        }
        raise_candidate_rate(result, rate);
    }
    void accumulate_uniform_interval(const RuntimeRayRegionGeometry &ray, F t, Interval &result) const {
        const auto &v = ray.region;
        const auto upper = v.extinction_upper();
        runtime_region_capability_branch(
            v, volume_table::ExtinctionVarying,
            [&] {
                result.heterogeneous.store(true);
                add_uniform_varying_extinction(result, v, upper);
                accumulate_uniform_varying_control(v, upper, result, result);
            },
            [&] { add_homogeneous_extinction(result, v); });
        accumulate_uniform_scattering(v, upper, role_ == QueryRole::Transport, result, result, result);
        accumulate_uniform_emission(v, ray, t, includes_emission(), result, result, result);
    }
    void interval_region(const RuntimeRayRegionGeometry &ray, F t, Interval &result) const {
        result.end.store(minimum(result.end.load(), ray.exit.load()));
        runtime_region_capability_branch(
            ray.region, volume_table::Grid, [&] { accumulate_grid_interval(ray, t, result); },
            [&] { accumulate_uniform_interval(ray, t, result); });
    }

  public:
    using MediumTraversalCursor::MediumTraversalCursor;
    Interval interval(F t, F limit, bool control = true) {
        if (statistics) statistics->intervals.store(statistics->intervals.load() + (1u));
        Interval result{{next_entry(t, limit)}};
        for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) { interval_region(ray, t, result); });

        add_homogeneous_tracking_rates(result, result);
        if_(geometry_failed(), [&] { result.end.store(runtime_geometry_nan()); });
        return result;
    }
};
class Walker {
    MediumRayQuery query_;
    TrackingCursor cursor_;

  public:
    Walker(const VolumeTables &tables, const VolumeAggregateResources &aggregate, V3 o, V3 d, F limit,
                  U medium = UInt{0u}, bool emission = false, QueryStatistics *statistics = nullptr,
                  bool control = true, QueryRole role = QueryRole::Transport)
        : query_(tables, aggregate, o, d, limit, medium, emission), cursor_(query_, statistics, control, role) {}
    Walker(const VolumeResources &volumes, V3 o, V3 d, F limit, U medium = UInt{0u}, bool emission = false,
           QueryStatistics *statistics = nullptr, bool control = true, QueryRole role = QueryRole::Transport)
        : Walker(require_runtime_volumes(volumes).tables, require_runtime_volumes(volumes).aggregate,
                 o, d, limit, medium, emission, statistics, control, role) {}
    const MediumRayQuery &query() const { return query_; }
    Bool geometry_failed() const { return cursor_.geometry_failed(); }
    UInt cached_count() const { return cursor_.cached_count(); }
    Bool cache_overflow() const { return cursor_.cache_overflow(); }
    void reset() { cursor_.reset(); }
    Interval interval(F t, F end, bool control = true) { return cursor_.interval(t, end, control); }
    Coefficients coefficients(F t) { return cursor_.coefficients(t); }
    Float3 scattering(F t) { return cursor_.scattering(t); }
    Float3 heterogeneous_extinction(F t) { return cursor_.heterogeneous_extinction(t); }
    Float3 grid_emission(F t) { return cursor_.grid_emission(t); }
};
} // namespace sowilo::dsl::volume
