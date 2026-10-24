#pragma once
#include "field/field_runtime.hpp"
#include "medium/material_runtime.hpp"
#include "scene/query/region_capability.hpp"
#include "medium/extinction_interval.hpp"
#include "transport/proposal_interval.hpp"

namespace sowilo::dsl::volume {
template <class Region>
inline void note_grid_variation(const Region &region, bool transport, bool emission, IntervalFlags &result) {
    if (transport)
        runtime_if_region_capability(region, volume_table::ScatteringSupport,
                                     [&] { result.scattering_varying.store(true); });
    if (emission)
        runtime_if_region_capability(region, volume_table::Emissive, [&] { result.emission_varying.store(true); });
}
template <class Region, class Value>
inline void accumulate_grid_scattering_guide(const Region &region, const Value &cell, bool transport,
                                             ProposalSupport &result) {
    if (transport) {
        Var<runes::float3> guide = scale(region.medium.sigma_s, cell.density_mean * region.medium.density_scale);
        runtime_if_region_capability(region, volume_table::Material, [&] {
            guide.store(cell.extinction_upper * runtime_field_upper(region.tables, region.material().albedo));
        });
        result.scattering_average.store(result.scattering_average.load() + (guide.load()));
    }
}
template <class Region, class Value>
inline void accumulate_grid_source_bound(const Region &region, const Value &cell, bool emission,
                                         ProposalSupport &result) {
    if (emission)
        runtime_if_region_capability(region, volume_table::Emissive, [&] {
            result.grid_source_bound.store(result.grid_source_bound.load() +
                                           (cell.density_upper * region.medium.density_scale));
        });
}
template <class Region, class Cell>
inline void accumulate_grid_residual_control(const Region &region, const Cell &cell, ResidualControlValue &result) {
    result.heterogeneous_extinction_control.store(result.heterogeneous_extinction_control.load() +
                                                  (region.cell(cell.index.load()).residual_control));
}
inline void raise_extinction_majorant(MajorantRates &result, Var<float> &rate) {
    if_(rate.load() > 0.f,
        [&] { result.extinction_majorant.store(next_float_up(result.extinction_majorant.load() + rate.load())); });
}
inline void raise_candidate_rate(MajorantRates &result, Var<float> &rate) {
    if_(rate.load() > 0.f,
        [&] { result.candidate_rate.store(next_float_up(result.candidate_rate.load() + rate.load())); });
}
template <class Region, class Upper>
inline void accumulate_uniform_varying_control(const Region &region, const Upper &upper, ResidualControlValue &residual,
                                               MajorantRates &rates) {
    residual.heterogeneous_extinction_control.store(residual.heterogeneous_extinction_control.load() +
                                                    (region.cell(UInt{0u}).residual_control));
    const auto rate = maximum_component(upper);
    if_(rate > 0.f, [&] {
        rates.extinction_majorant.store(next_float_up(rates.extinction_majorant.load() + rate));
        rates.candidate_rate.store(next_float_up(rates.candidate_rate.load() + rate));
    });
}
template <class Region, class Upper>
inline void accumulate_uniform_scattering(const Region &region, const Upper &upper, bool transport,
                                          ProposalSupport &support, IntervalFlags &flags,
                                          HomogeneousProposal &homogeneous) {
    if (transport) {
        Var<runes::float3> scattering = region.medium.sigma_s;
        runtime_if_region_capability(region, volume_table::Material, [&] {
            Var<runes::float3> extinction = region.extinction_proxy();
            runtime_if_region_capability(region, volume_table::ExtinctionVarying, [&] { extinction.store(upper); });
            // A conservative bound is a support proxy, not the physical
            // coefficient of a constant medium.
            scattering.store(extinction.load() * runtime_field_upper(region.tables, region.material().albedo));
        });
        support.scattering_average.store(support.scattering_average.load() + (scattering.load()));
        runtime_region_capability_branch(
            region, volume_table::ScatteringVarying,
            [&] {
                flags.scattering_varying.store(true);
                flags.heterogeneous.store(true);
            },
            [&] {
                homogeneous.homogeneous_scattering.store(homogeneous.homogeneous_scattering.load() +
                                                         (scattering.load()));
            });
    }
}
template <class Region, class Ray>
inline void accumulate_uniform_emission(const Region &region, const Ray &ray, F t, bool emission,
                                        ProposalSupport &support, IntervalFlags &flags,
                                        HomogeneousProposal &homogeneous) {
    if (emission) {
        runtime_region_capability_branch(
            region, volume_table::EmissionVarying,
            [&] {
                support.grid_source_bound.store(support.grid_source_bound.load() + (1.f));
                flags.emission_varying.store(true);
                flags.heterogeneous.store(true);
            },
            [&] {
                runtime_region_capability_branch(
                    region, volume_table::Thermal,
                    [&] {
                        homogeneous.homogeneous_emission.store(
                            homogeneous.homogeneous_emission.load() +
                            (runtime_coefficients(region, ray.local(t), Float{1.f}).emission.load()));
                    },
                    [&] {
                        homogeneous.homogeneous_emission.store(homogeneous.homogeneous_emission.load() +
                                                               (region.medium.emission));
                    });
            });
    }
}
inline void add_homogeneous_tracking_rates(const HomogeneousExtinction &extinction, MajorantRates &rates) {
    const auto h = maximum_component(extinction.homogeneous_extinction.load());
    if_((rates.extinction_majorant.load() > 0.f) | (h > 0.f),
        [&] { rates.extinction_majorant.store(next_float_up(rates.extinction_majorant.load() + h)); });
    if_((rates.candidate_rate.load() > 0.f) | (h > 0.f),
        [&] { rates.candidate_rate.store(next_float_up(rates.candidate_rate.load() + h)); });
}
} // namespace sowilo::dsl::volume
