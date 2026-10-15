#pragma once
#include "medium/material_runtime.hpp"
#include "scene/query/ray_query_state.hpp"
#include "scene/query/region_capability.hpp"
#include "scene/query_statistics.hpp"
#include <stdexcept>
#include <utility>

namespace sowilo::gpu::volume {
class MediumTraversalCursor {
    RuntimeRayQueryState state_;
  protected:
    const MediumRayQuery &query;
    QueryRole role_;
    QueryStatistics *statistics;
    bool includes_emission() const { return role_ == QueryRole::Transport && query.includes_emission(); }
    void require_transport() const {
        if (role_ != QueryRole::Transport)
            throw std::logic_error("transport coefficients requested from an extinction-only cursor");
    }
  public:
    explicit MediumTraversalCursor(const MediumRayQuery &q, QueryStatistics *stats = nullptr,
                                   bool control = true, QueryRole role = QueryRole::Transport)
        : state_(q, role, true), query(q), role_(role), statistics(stats) {}
    MediumTraversalCursor(MediumRayQuery &&, QueryStatistics * = nullptr, bool = true, QueryRole = QueryRole::Transport) = delete;
    MediumTraversalCursor(const MediumRayQuery &&, QueryStatistics * = nullptr, bool = true, QueryRole = QueryRole::Transport) = delete;
    MediumTraversalCursor(const MediumTraversalCursor &) = delete;
    MediumTraversalCursor &operator=(const MediumTraversalCursor &) = delete;
    void reset() { state_.reset(); }
    Float next_entry(F t, F limit, Var<std::uint32_t> *bounds = nullptr, Var<std::uint32_t> *leaves = nullptr) {
        return state_.next_entry(t, limit, bounds, leaves);
    }
    template<class Visitor>
    void for_each_active(F t, Visitor &&visitor, Var<std::uint32_t> *bounds = nullptr, Var<std::uint32_t> *leaves = nullptr) {
        state_.for_each_active(t, std::forward<Visitor>(visitor), bounds, leaves);
    }
    Bool geometry_failed() const { return state_.geometry_failed(); }
    UInt cached_count() const { return state_.cached_count(); }
    Bool cache_overflow() const { return state_.cache_overflow(); }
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
} // namespace sowilo::gpu::volume
