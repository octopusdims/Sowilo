#pragma once
#include "medium/material_runtime.hpp"
#include "scene/query/ray_query_state.hpp"
#include "scene/query/spectral_medium.hpp"
#include "scene/query_statistics.hpp"
#include <stdexcept>
#include <utility>

namespace sowilo::dsl::volume {
class MediumTraversalCursor {
    RuntimeRayQueryState state_;

  protected:
    const MediumRayQuery &query;
    QueryRole role_;
    QueryStatistics *statistics;
    const SpectralContext *spectral_;
    bool includes_emission() const { return role_ == QueryRole::Transport && query.includes_emission(); }
    void require_transport() const {
        if (role_ != QueryRole::Transport)
            throw std::logic_error("transport coefficients requested from an extinction-only cursor");
    }
    SpectralMediumSample spectral_sample(const RuntimeRayRegionGeometry &ray, F t, bool transport,
                                         bool emission = false) const {
        if (query.tables().recording.spectral_spatial)
            return spatial_spectral_medium_sample(query.tables(), ray.region, *spectral_, ray.local(t), ray.density(t),
                                                  transport, emission);
        return spectral_medium_sample(query.tables(), ray.region, *spectral_, transport, emission);
    }

  public:
    explicit MediumTraversalCursor(const MediumRayQuery &q, QueryStatistics *stats = nullptr,
                                   QueryRole role = QueryRole::Transport, const SpectralContext *spectral = nullptr)
        : state_(q, role, true), query(q), role_(role), statistics(stats), spectral_(spectral) {}
    MediumTraversalCursor(MediumRayQuery &&, QueryStatistics * = nullptr, QueryRole = QueryRole::Transport,
                          const SpectralContext * = nullptr) = delete;
    MediumTraversalCursor(const MediumRayQuery &&, QueryStatistics * = nullptr, QueryRole = QueryRole::Transport,
                          const SpectralContext * = nullptr) = delete;
    MediumTraversalCursor(const MediumTraversalCursor &) = delete;
    MediumTraversalCursor &operator=(const MediumTraversalCursor &) = delete;
    void reset() { state_.reset(); }
    Float next_entry(F t, F limit, Var<std::uint32_t> *bounds = nullptr, Var<std::uint32_t> *leaves = nullptr) {
        return state_.next_entry(t, limit, bounds, leaves);
    }
    template <class Visitor>
    void for_each_active(F t, Visitor &&visitor, Var<std::uint32_t> *bounds = nullptr,
                         Var<std::uint32_t> *leaves = nullptr) {
        state_.for_each_active(t, std::forward<Visitor>(visitor), bounds, leaves);
    }
    Bool geometry_failed() const { return state_.geometry_failed(); }
    UInt cached_count() const { return state_.cached_count(); }
    Bool cache_overflow() const { return state_.cache_overflow(); }
    Coefficients coefficients(F t, Var<runes::float3> *heterogeneous = nullptr) {
        require_transport();
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Coefficients result;
        if (heterogeneous) heterogeneous->store(runes::float3{});
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) {
            const auto accumulate_heterogeneous = [&](V3 extinction) {
                if (heterogeneous)
                    if_(ray.region.has(volume_table::Grid | volume_table::ExtinctionVarying),
                        [&] { heterogeneous->store(heterogeneous->load() + extinction); });
            };
            if (spectral_) {
                const auto sample = spectral_sample(ray, t, true, includes_emission());
                const auto extinction = splat(sample.extinction);
                result.extinction.store(result.extinction.load() + extinction);
                result.scattering.store(result.scattering.load() + splat(sample.scattering));
                result.absorption.store(result.absorption.load() + splat(sample.absorption));
                if (includes_emission()) result.emission.store(result.emission.load() + splat(sample.emission));
                accumulate_heterogeneous(extinction);
                return;
            }
            const auto value = runtime_coefficients(ray.region, ray.local(t), ray.density(t), includes_emission());
            result.extinction.store(result.extinction.load() + (value.extinction.load()));
            result.scattering.store(result.scattering.load() + (value.scattering.load()));
            result.absorption.store(result.absorption.load() + (value.absorption.load()));
            if (includes_emission()) result.emission.store(result.emission.load() + (value.emission.load()));
            if (heterogeneous) accumulate_heterogeneous(value.extinction.load());
        });
        if_(state_.geometry_failed(), [&] {
            result.extinction.store(runtime_geometry_nan3());
            result.scattering.store(runtime_geometry_nan3());
            result.absorption.store(runtime_geometry_nan3());
            if (includes_emission()) result.emission.store(runtime_geometry_nan3());
            if (heterogeneous) heterogeneous->store(runtime_geometry_nan3());
        });
        return result;
    }
    Float3 scattering(F t) {
        require_transport();
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) {
            if (spectral_) {
                const auto sample = spectral_sample(ray, t, true);
                result.store(result.load() + splat(sample.scattering));
            } else {
                result.store(result.load() + (runtime_scattering(ray.region, ray.local(t), ray.density(t))));
            }
        });
        if_(state_.geometry_failed(), [&] { result.store(runtime_geometry_nan3()); });
        return result.load();
    }
    Float3 heterogeneous_extinction(F t) {
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) {
            if_(ray.region.has(volume_table::Grid | volume_table::ExtinctionVarying), [&] {
                if (spectral_)
                    result.store(result.load() + splat(spectral_sample(ray, t, false).extinction));
                else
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
            if_(ray.region.has(volume_table::Grid | volume_table::EmissionVarying) &
                    ray.region.has(volume_table::Emissive),
                [&] {
                    if (spectral_) {
                        result.store(result.load() + splat(spectral_sample(ray, t, false, true).emission));
                        return;
                    }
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
} // namespace sowilo::dsl::volume
