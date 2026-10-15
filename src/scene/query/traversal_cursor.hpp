#pragma once
#include "medium/interval_bounds.hpp"
#include "medium/runtime_material.hpp"
#include "scene/query/control_cell.hpp"
#include "scene/query/ray_query_state.hpp"
#include "scene/query/region_capability.hpp"
#include "scene/query_statistics.hpp"
#include "scene/query/interval.hpp"
#include "transport/interval_control.hpp"
#include <stdexcept>
#include <utility>

namespace sowilo::gpu::volume {
class RuntimeTraversalCursor {
    const RuntimeMediumRayQuery &query;
    RuntimeRayQueryState state_;
    QueryRole role_;
    bool includes_emission() const { return role_ == QueryRole::Transport && query.includes_emission(); }
    void require_transport() const {
        if (role_ != QueryRole::Transport)
            throw std::logic_error("transport coefficients requested from an extinction-only cursor");
    }
    QueryStatistics *statistics;
    void accumulate_grid_interval(const RuntimeRayRegionGeometry &ray, F t, Interval &result) const {
        const auto &v = ray.region;
        result.heterogeneous.store(true);
        note_grid_variation(v, role_ == QueryRole::Transport, includes_emission(), result);
        const auto cell = runtime_control_cell(ray, t);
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
    explicit RuntimeTraversalCursor(const RuntimeMediumRayQuery &q, QueryStatistics *stats = nullptr,
                                    bool control = true, QueryRole role = QueryRole::Transport)
        : query(q), state_(q, role, true), role_(role), statistics(stats) {}
    RuntimeTraversalCursor(RuntimeMediumRayQuery &&, QueryStatistics * = nullptr, bool = true,
                           QueryRole = QueryRole::Transport) = delete;
    RuntimeTraversalCursor(const RuntimeMediumRayQuery &&, QueryStatistics * = nullptr, bool = true,
                           QueryRole = QueryRole::Transport) = delete;
    RuntimeTraversalCursor(const RuntimeTraversalCursor &) = delete;
    RuntimeTraversalCursor &operator=(const RuntimeTraversalCursor &) = delete;
    RuntimeRayQueryState &state() { return state_; }
    const RuntimeRayQueryState &state() const { return state_; }
    void reset() { state_.reset(); }
    Interval interval(F t, F limit, bool control = true) {
        if (statistics) statistics->intervals.store(statistics->intervals.load() + (1u));
        Interval result{{state_.next_entry(t, limit)}};
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) { interval_region(ray, t, result); });

        add_homogeneous_tracking_rates(result, result);
        if_(state_.geometry_failed(), [&] { result.end.store(runtime_geometry_nan()); });
        return result;
    }
    Coefficients coefficients(F t) {
        require_transport();
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Coefficients result;
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) {
            const auto value = runtime_coefficients(ray.region, ray.local(t), ray.density(t), includes_emission());
            result.extinction.store(result.extinction.load() + (value.extinction.load()));
            result.scattering.store(result.scattering.load() + (value.scattering.load()));
            result.absorption.store(result.absorption.load() + (value.absorption.load()));
            if (includes_emission()) result.emission.store(result.emission.load() + (value.emission.load()));
        });
        if_(state_.geometry_failed(), [&] {
            result.extinction.store(runtime_geometry_nan3());
            result.scattering.store(runtime_geometry_nan3());
            result.absorption.store(runtime_geometry_nan3());
            if (includes_emission()) result.emission.store(runtime_geometry_nan3());
        });
        return result;
    }
    Float3 scattering(F t) {
        require_transport();
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) {
            result.store(result.load() + (runtime_scattering(ray.region, ray.local(t), ray.density(t))));
        });
        if_(state_.geometry_failed(), [&] { result.store(runtime_geometry_nan3()); });
        return result.load();
    }
    Float3 heterogeneous_extinction(F t) {
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) {
            runtime_if_region_capability(ray.region, volume_table::Grid | volume_table::ExtinctionVarying, [&] {
                result.store(result.load() + (runtime_extinction(ray.region, ray.local(t), ray.density(t))));
            });
        });
        if_(state_.geometry_failed(), [&] { result.store(runtime_geometry_nan3()); });
        return result.load();
    }
    Float3 grid_emission(F t) {
        require_transport();
        if (statistics) statistics->emission_queries.store(statistics->emission_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) {
            if (ray.region.tables.recording.may_have_region(volume_table::Grid | volume_table::EmissionVarying) &&
                ray.region.tables.recording.may_have_region(volume_table::Emissive))
                if_(ray.region.has(volume_table::Grid | volume_table::EmissionVarying) &
                        ray.region.has(volume_table::Emissive),
                    [&] {
                        const auto density = ray.density(t);
                        const auto local = ray.local(t);
                        const auto absorption = runtime_absorption(ray.region, local, density);
                        result.store(result.load() +
                                     (runtime_emission_from_absorption(ray.region, local, density, absorption)));
                    });
        });
        if_(state_.geometry_failed(), [&] { result.store(runtime_geometry_nan3()); });
        return result.load();
    }
};
class RuntimeWalker {
    RuntimeMediumRayQuery query_;
    RuntimeTraversalCursor cursor_;

  public:
    RuntimeWalker(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, V3 o, V3 d, F limit,
                  U medium = UInt{0u}, bool emission = false, QueryStatistics *statistics = nullptr,
                  bool control = true, QueryRole role = QueryRole::Transport)
        : query_(tables, aggregate, o, d, limit, medium, emission), cursor_(query_, statistics, control, role) {}
    const RuntimeMediumRayQuery &query() const { return query_; }
    RuntimeRayQueryState &state() { return cursor_.state(); }
    const RuntimeRayQueryState &state() const { return cursor_.state(); }
    void reset() { cursor_.reset(); }
    Interval interval(F t, F end, bool control = true) { return cursor_.interval(t, end, control); }
    Coefficients coefficients(F t) { return cursor_.coefficients(t); }
    Float3 scattering(F t) { return cursor_.scattering(t); }
    Float3 heterogeneous_extinction(F t) { return cursor_.heterogeneous_extinction(t); }
    Float3 grid_emission(F t) { return cursor_.grid_emission(t); }
};
} // namespace sowilo::gpu::volume
