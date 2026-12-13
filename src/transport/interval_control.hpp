#pragma once
#include "core/shader.hpp"
#include "field/field_runtime.hpp"
#include "medium/material_runtime.hpp"
#include "medium/extinction_interval.hpp"
#include "transport/proposal_interval.hpp"

namespace sowilo::dsl::volume {
template <class Region>
inline void note_grid_variation(const Region &region, bool transport, bool emission, IntervalFlags &result) {
    if (transport)
        $if (region.has(volume_table::ScatteringSupport)) {
            result.scattering_varying = true;
        };
    if (emission)
        $if (region.has(volume_table::Emissive)) {
            result.emission_varying = true;
        };
}
template <class Region, class Value>
inline void accumulate_grid_scattering_guide(const Region &region, const Value &cell, bool transport,
                                             ProposalSupport &result) {
    if (transport) {
        Var guide = region.medium.sigma_s * (cell.density_mean * region.medium.density_scale);
        $if (region.has(volume_table::Material)) {
            guide = cell.extinction_upper * runtime_field_upper(region.tables, region.material().albedo);
        };
        result.scattering_average += guide;
    }
}
template <class Region, class Value>
inline void accumulate_grid_source_bound(const Region &region, const Value &cell, bool emission,
                                         ProposalSupport &result) {
    if (emission)
        $if (region.has(volume_table::Emissive)) {
            result.grid_source_bound += cell.density_upper * region.medium.density_scale;
        };
}
template <class Region, class Cell>
inline void accumulate_grid_residual_control(const Region &region, const Cell &cell, ResidualControlValue &result) {
    result.heterogeneous_extinction_control += region.cell(cell.index).residual_control;
}
inline void raise_extinction_majorant(MajorantRates &result, Var<float> &rate) {
    $if (rate > 0.f) {
        result.extinction_majorant = next_float_up(result.extinction_majorant + rate);
    };
}
inline void raise_candidate_rate(MajorantRates &result, Var<float> &rate) {
    $if (rate > 0.f) {
        result.candidate_rate = next_float_up(result.candidate_rate + rate);
    };
}
template <class Region, class Upper>
inline void accumulate_uniform_varying_control(const Region &region, const Upper &upper, ResidualControlValue &residual,
                                               MajorantRates &rates) {
    residual.heterogeneous_extinction_control += region.cell(UInt{0u}).residual_control;
    const auto rate = maximum_component(upper);
    $if (rate > 0.f) {
        rates.extinction_majorant = next_float_up(rates.extinction_majorant + rate);
        rates.candidate_rate = next_float_up(rates.candidate_rate + rate);
    };
}
template <class Region, class Upper>
inline void accumulate_uniform_scattering(const Region &region, const Upper &upper, bool transport,
                                          ProposalSupport &support, IntervalFlags &flags,
                                          HomogeneousProposal &homogeneous) {
    if (transport) {
        Var scattering = region.medium.sigma_s;
        $if (region.has(volume_table::Material)) {
            Var extinction = region.extinction_proxy();
            $if (region.has(volume_table::ExtinctionVarying)) {
                extinction = upper;
            };
            // A conservative bound is a support proxy, not the physical
            // coefficient of a constant medium.
            scattering = extinction * runtime_field_upper(region.tables, region.material().albedo);
        };
        support.scattering_average += scattering;
        $if (region.has(volume_table::ScatteringVarying)) {
            flags.scattering_varying = true;
            flags.heterogeneous = true;
        } $else {
            homogeneous.homogeneous_scattering += scattering;
        };
    }
}
template <class Region, class Ray>
inline void accumulate_uniform_emission(const Region &region, const Ray &ray, Float t, bool emission,
                                        ProposalSupport &support, IntervalFlags &flags,
                                        HomogeneousProposal &homogeneous) {
    if (emission) {
        $if (region.has(volume_table::EmissionVarying)) {
            support.grid_source_bound += 1.f;
            flags.emission_varying = true;
            flags.heterogeneous = true;
        } $else {
            $if (region.has(volume_table::Thermal)) {
                homogeneous.homogeneous_emission +=
                    def(runtime_coefficients(region, ray.local(t), Float{1.f}).emission);
            } $else {
                homogeneous.homogeneous_emission += region.medium.emission;
            };
        };
    }
}
inline void add_homogeneous_tracking_rates(const HomogeneousExtinction &extinction, MajorantRates &rates) {
    const auto h = maximum_component(extinction.homogeneous_extinction);
    $if (any(rates.extinction_majorant > 0.f, h > 0.f)) {
        rates.extinction_majorant = next_float_up(rates.extinction_majorant + h);
    };
    $if (any(rates.candidate_rate > 0.f, h > 0.f)) {
        rates.candidate_rate = next_float_up(rates.candidate_rate + h);
    };
}
} // namespace sowilo::dsl::volume
