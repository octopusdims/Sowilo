#pragma once
#include "core/shader.hpp"
#include "scene/query/traversal_cursor.hpp"
#include "medium/control_cell.hpp"
#include "medium/interval_bounds.hpp"
#include "transport/interval.hpp"
#include "transport/interval_control.hpp"
#include <numbers>

namespace sowilo::dsl::volume {
// Estimator rates and proposal support are assembled over the scene cursor.
class TrackingCursor : public MediumTraversalCursor {
    static Bool positive_spectral_bound(Float value) { return (bitcast<std::uint32_t>(value) & 0x7fffffffu) != 0u; }

    static Float spectral_paper_control(Float lower, Float mean, Float upper, Float diagonal) {
        Var control = mean;
        const auto range = upper - lower;
        const auto optical_depth = diagonal * range;
        $if (all(range > 0.f, optical_depth > 1.f)) {
            const auto e = std::numbers::ln2_v<float> / optical_depth;
            Var delta = 0.f;
            $if (e < .01f) {
                delta = e * (1.f + e * (.5f + e * (1.f / 6.f + e / 24.f)));
            } $else {
                delta = exp(e) - 1.f;
            };
            control = clamp(lower + range * delta, lower, mean);
        };
        return control;
    }

    static Float add_spectral_bounds(Interval &result, const SpectralExtinctionBounds &k, Float density_lower,
                                     Float density_mean, Float density_upper, Float scale, Float diagonal) {
        // Match point evaluation's k * (rho * density_scale) grouping. Raw
        // cell bounds already cover the padded trilinear stencil.
        const auto low = maximum(next_float_down(k.lower * (density_lower * scale)), 0.f);
        Var high = 0.f;
        $if (all(positive_spectral_bound(k.upper), positive_spectral_bound(density_upper),
                 positive_spectral_bound(scale))) {
            high = maximum(next_float_up(k.upper * (density_upper * scale)), 0x1p-126f);
        };
        const auto mean = clamp(k.mean * (density_mean * scale), low, high);
        add_grid_extinction_bounds(result, Float3{high}, Float3{low}, Float3{mean});
        const auto control = spectral_paper_control(low, mean, high, diagonal);
        result.heterogeneous_extinction_control += control;
        return high;
    }

    void spectral_grid_interval(const RuntimeRayRegionGeometry &ray, Float t, Interval &result,
                                const SpatialSpectralLookup &lookup, const SpectralExtinctionBounds &k,
                                Float root_diameter) const {
        const auto &region = ray.region;
        result.heterogeneous = true;
        note_grid_variation(region, role_ == QueryRole::Transport, includes_emission(), result);
        Var depth = 0u;
        const auto cell = runtime_control_cell(region, ray.origin, ray.direction, t, &depth);
        Var index = def(cell.index);
        const auto lower = def(cell.lower), upper = def(cell.upper);
        const auto lo = make_float3(next_float_down(lower.x), next_float_down(lower.y), next_float_down(lower.z));
        const auto hi = make_float3(next_float_up(upper.x), next_float_up(upper.y), next_float_up(upper.z));
        const auto fallback = !table_contains(lo, hi, ray.local(t));
        auto *fallbacks = statistics && statistics->cell_fallbacks ? &*statistics->cell_fallbacks : nullptr;
        $if (fallback) {
            index = 0u;
            depth = 0u;
            if (fallbacks) *fallbacks += 1u;
        } $else {
            auto axis = [&](Float origin, Float direction, Float a, Float b) {
                $if (direction != 0.f) {
                    Var face = b;
                    $if (direction < 0.f) {
                        face = a;
                    };
                    result.end = certified_spectral_cell_exit(origin, direction, face, t, result.end, fallbacks);
                };
            };
            axis(ray.origin.x, ray.direction.x, lo.x, hi.x);
            axis(ray.origin.y, ray.direction.y, lo.y, hi.y);
            axis(ray.origin.z, ray.direction.z, lo.z, hi.z);
        };
        const auto record = region.cell(index);
        // Outside a leaf certificate, the root upper covers every point and
        // a zero lower also covers the zero-density exterior.
        // The relative stencil margin accounts for rounding of normal values.
        // Subtract a separate absolute guard for flushed trilinear terms.
        Var density_lower = maximum(record.density_lower - 0x1p-122f, 0.f);
        $if (fallback) {
            density_lower = 0.f;
        };
        const auto diagonal = root_diameter * exp2(-cast<float>(depth));
        Var<float> rate = add_spectral_bounds(result, k, density_lower, record.density_mean, record.density_upper,
                                              region.medium.density_scale, diagonal);
        raise_extinction_majorant(result, rate);
        if (includes_emission()) {
            accumulate_grid_source_bound(region, record, true, result);
            const auto source_rate = region.medium.emission_sampling_rate;
            $if (all(rate == 0.f, source_rate > 0.f, positive_spectral_bound(record.density_upper),
                     region.has(volume_table::Emissive))) {
                $if (positive_spectral_bound(lookup.ordinary_emission(region))) {
                    rate = source_rate;
                };
            };
        }
        raise_candidate_rate(result, rate);
    }

    void spectral_uniform_interval(const TableRegion &region, Interval &result, const SpatialSpectralLookup &lookup,
                                   const SpectralExtinctionBounds &k, Float diameter) const {
        Var rate = 0.f;
        $if (region.has(volume_table::ExtinctionVarying)) {
            result.heterogeneous = true;
            rate = add_spectral_bounds(result, k, Float{1.f}, Float{1.f}, Float{1.f}, Float{1.f}, diameter);
        } $else {
            result.homogeneous_extinction += k.upper;
            $if (positive_spectral_bound(k.upper)) {
                rate = maximum(k.upper, 0x1p-126f);
            };
        };
        raise_extinction_majorant(result, rate);
        raise_candidate_rate(result, rate);
        const bool transport = role_ == QueryRole::Transport;
        const bool emission = includes_emission();
        if (transport) {
            $if (region.has(volume_table::ScatteringVarying)) {
                result.scattering_varying = true;
                result.heterogeneous = true;
            } $else {
                Var scattering = 0.f;
                $if (region.has(volume_table::Material)) {
                    const auto albedo = lookup.value(
                        [](const auto &c) { return c.albedo; },
                        [&] { return lookup.optical(table_field(region.tables, region.material().albedo).lower); });
                    scattering = k.upper * albedo;
                } $else {
                    scattering = lookup.legacy_s(region);
                };
                const auto value = Float3{scattering};
                result.homogeneous_scattering += value;
                result.scattering_average += value;
            };
        }
        if (emission)
            $if (region.has(volume_table::Emissive)) {
                const auto ordinary = lookup.ordinary_emission(region);
                const auto add_source = [&](Float source) { result.homogeneous_emission += source; };
                if (!query.tables().recording.spectral_thermal) {
                    add_source(ordinary);
                    return;
                }
                Var source = ordinary;
                $if (region.has(volume_table::Thermal)) {
                    $if (region.has(volume_table::EmissionVarying)) {
                        result.emission_varying = true;
                        result.heterogeneous = true;
                    } $else {
                        Var absorption = 0.f;
                        $if (region.has(volume_table::Material)) {
                            const auto albedo = lookup.value(
                                [](const auto &c) { return c.albedo; },
                                [&] {
                                    return lookup.optical(table_field(region.tables, region.material().albedo).lower);
                                });
                            absorption = k.upper * (1.f - albedo);
                        } $else {
                            absorption = lookup.legacy_a(region);
                        };
                        // A nonvarying thermal field has an empty temperature grid.
                        const auto thermal = spectral_thermal_source(region, *spectral_, absorption, [&] {
                            return (Float{0.f} - region.medium.temperature_offset) * region.medium.temperature_scale;
                        });
                        source += thermal;
                    };
                };
                add_source(source);
            };
    }

    void accumulate_grid_interval(const RuntimeRayRegionGeometry &ray, Float t, Interval &result) const {
        const auto &v = ray.region;
        result.heterogeneous = true;
        note_grid_variation(v, role_ == QueryRole::Transport, includes_emission(), result);
        const auto cell = runtime_control_cell(ray.region, ray.origin, ray.direction, t);
        auto axis = [&](Float o, Float d, Float lo, Float hi) {
            const auto next = maximum(next_float_up(t), 0x1p-126f);
            $if (d > 0.f) {
                result.end = minimum(result.end, maximum(next, (hi - o) / d));
            };
            $if (d < 0.f) {
                result.end = minimum(result.end, maximum(next, (lo - o) / d));
            };
        };
        axis(ray.origin.x, ray.direction.x, cell.lower.x, cell.upper.x);
        axis(ray.origin.y, ray.direction.y, cell.lower.y, cell.upper.y);
        axis(ray.origin.z, ray.direction.z, cell.lower.z, cell.upper.z);
        const auto record = v.cell(cell.index);
        const auto hi = record.extinction_upper, lo = record.extinction_lower, mean = record.extinction_mean;
        accumulate_grid_scattering_guide(v, record, role_ == QueryRole::Transport, result);
        accumulate_grid_source_bound(v, record, includes_emission(), result);
        add_grid_extinction_bounds(result, hi, lo, mean);
        accumulate_grid_residual_control(v, cell, result);
        Var rate = maximum_component(hi);
        raise_extinction_majorant(result, rate);
        if (includes_emission()) {
            const auto emission_rate = v.medium.emission_sampling_rate;
            $if (all(emission_rate > 0.f, record.density_upper > 0.f, rate == 0.f)) {
                rate = emission_rate;
            };
        }
        raise_candidate_rate(result, rate);
    }
    void accumulate_uniform_interval(const RuntimeRayRegionGeometry &ray, Float t, Interval &result) const {
        const auto &v = ray.region;
        const auto upper = v.extinction_upper();
        $if (v.has(volume_table::ExtinctionVarying)) {
            result.heterogeneous = true;
            add_uniform_varying_extinction(result, v, upper);
            accumulate_uniform_varying_control(v, upper, result, result);
        } $else {
            add_homogeneous_extinction(result, v);
        };
        accumulate_uniform_scattering(v, upper, role_ == QueryRole::Transport, result, result, result);
        accumulate_uniform_emission(v, ray, t, includes_emission(), result, result, result);
    }
    void interval_region(const RuntimeRayRegionGeometry &ray, Float t, Interval &result) const {
        result.end = minimum(result.end, ray.exit);
        if (spectral_) {
            if (query.tables().recording.spectral_spatial) {
                const SpatialSpectralLookup lookup(query.tables(), ray.region, *spectral_);
                const auto k = spectral_extinction_bounds(lookup, ray.region);
                const auto diameter = query.tables().spectral_diameters->read(ray.region.id);
                $if (ray.region.has(volume_table::Grid)) {
                    spectral_grid_interval(ray, t, result, lookup, k, diameter);
                } $else {
                    spectral_uniform_interval(ray.region, result, lookup, k, diameter);
                };
                return;
            }
            const bool transport = role_ == QueryRole::Transport;
            const auto sample =
                spectral_medium_sample(query.tables(), ray.region, *spectral_, transport, includes_emission());
            result.homogeneous_extinction += sample.extinction;
            if (transport) {
                result.homogeneous_scattering += sample.scattering;
                result.scattering_average += sample.scattering;
            }
            if (includes_emission()) result.homogeneous_emission += sample.emission;
            return;
        }
        $if (ray.region.has(volume_table::Grid)) {
            accumulate_grid_interval(ray, t, result);
        } $else {
            accumulate_uniform_interval(ray, t, result);
        };
    }

  public:
    using MediumTraversalCursor::MediumTraversalCursor;
    Interval interval(Float t, Float limit) {
        if (statistics) statistics->intervals += 1u;
        Interval result{{next_entry(t, limit)}};
        for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) { interval_region(ray, t, result); });

        // Spatial spectral rates already include every region's upper term in
        // the same order as the physical point sum, including homogeneous terms.
        if (!spectral_ || !query.tables().recording.spectral_spatial) add_homogeneous_tracking_rates(result, result);
        $if (geometry_failed()) {
            result.end = runtime_geometry_nan();
        };
        return result;
    }
};
class Walker {
    MediumRayQuery query_;
    TrackingCursor cursor_;

  public:
    Walker(const VolumeTables &tables, const VolumeAggregateResources &aggregate, Float3 o, Float3 d, Float limit,
           UInt medium = UInt{0u}, bool emission = false, QueryStatistics *statistics = nullptr,
           QueryRole role = QueryRole::Transport, const SpectralContext *spectral = nullptr)
        : query_(tables, aggregate, o, d, limit, medium, emission), cursor_(query_, statistics, role, spectral) {}
    Walker(const VolumeResources &volumes, Float3 o, Float3 d, Float limit, UInt medium = UInt{0u},
           bool emission = false, QueryStatistics *statistics = nullptr, QueryRole role = QueryRole::Transport,
           const SpectralContext *spectral = nullptr)
        : Walker(require_runtime_volumes(volumes).tables, require_runtime_volumes(volumes).aggregate, o, d, limit,
                 medium, emission, statistics, role, spectral) {}
    const MediumRayQuery &query() const { return query_; }
    Bool geometry_failed() const { return cursor_.geometry_failed(); }
    UInt cached_count() const { return cursor_.cached_count(); }
    Bool cache_overflow() const { return cursor_.cache_overflow(); }
    void reset() { cursor_.reset(); }
    Interval interval(Float t, Float end) { return cursor_.interval(t, end); }
    Coefficients coefficients(Float t, Var<runes::float3> *heterogeneous = nullptr) {
        return cursor_.coefficients(t, heterogeneous);
    }
    Float3 scattering(Float t) { return cursor_.scattering(t); }
    Float3 heterogeneous_extinction(Float t) { return cursor_.heterogeneous_extinction(t); }
    Float3 grid_emission(Float t) { return cursor_.grid_emission(t); }
};
} // namespace sowilo::dsl::volume
