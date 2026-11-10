#pragma once
#include "scene/query/traversal_cursor.hpp"
#include "medium/control_cell.hpp"
#include "medium/interval_bounds.hpp"
#include "transport/interval.hpp"
#include "transport/interval_control.hpp"
#include <numbers>

namespace sowilo::dsl::volume {
// Estimator rates and proposal support are assembled over the scene cursor.
class TrackingCursor : public MediumTraversalCursor {
    static Bool positive_spectral_bound(F value) { return (bitcast<std::uint32_t>(value) & 0x7fffffffu) != 0u; }

    static Float spectral_paper_control(F lower, F mean, F upper, F diagonal) {
        Var<float> control = mean;
        const auto range = upper - lower;
        const auto optical_depth = diagonal * range;
        if_((range > 0.f) & (optical_depth > 1.f), [&] {
            const auto e = std::numbers::ln2_v<float> / optical_depth;
            Var<float> delta = 0.f;
            if_else(
                e < .01f, [&] { delta.store(e * (1.f + e * (.5f + e * (1.f / 6.f + e / 24.f)))); },
                [&] { delta.store(exp(e) - 1.f); });
            control.store(clamp(lower + range * delta.load(), lower, mean));
        });
        return control.load();
    }

    static Float add_spectral_bounds(Interval &result, const SpectralExtinctionBounds &k, F density_lower,
                                     F density_mean, F density_upper, F scale, F diagonal) {
        // Match point evaluation's k * (rho * density_scale) grouping. Raw
        // cell bounds already cover the padded trilinear stencil.
        const auto low = maximum(next_float_down(k.lower * (density_lower * scale)), 0.f);
        Var<float> high = 0.f;
        if_(positive_spectral_bound(k.upper) & positive_spectral_bound(density_upper) & positive_spectral_bound(scale),
            [&] { high.store(maximum(next_float_up(k.upper * (density_upper * scale)), 0x1p-126f)); });
        const auto mean = clamp(k.mean * (density_mean * scale), low, high.load());
        add_grid_extinction_bounds(result, splat(high.load()), splat(low), splat(mean));
        const auto control = spectral_paper_control(low, mean, high.load(), diagonal);
        result.heterogeneous_extinction_control.store(result.heterogeneous_extinction_control.load() + splat(control));
        return high.load();
    }

    void spectral_grid_interval(const RuntimeRayRegionGeometry &ray, F t, Interval &result,
                                const SpatialSpectralLookup &lookup, const SpectralExtinctionBounds &k,
                                F root_diameter) const {
        const auto &region = ray.region;
        result.heterogeneous.store(true);
        note_grid_variation(region, role_ == QueryRole::Transport, includes_emission(), result);
        Var<std::uint32_t> depth = 0u;
        const auto cell = runtime_control_cell(region, ray.origin, ray.direction, t, &depth);
        Var<std::uint32_t> index = cell.index.load();
        const auto lower = cell.lower.load(), upper = cell.upper.load();
        const auto lo = make_float3(next_float_down(extract<0>(lower)), next_float_down(extract<1>(lower)),
                                    next_float_down(extract<2>(lower)));
        const auto hi = make_float3(next_float_up(extract<0>(upper)), next_float_up(extract<1>(upper)),
                                    next_float_up(extract<2>(upper)));
        const auto fallback = !table_contains(lo, hi, ray.local(t));
        auto *fallbacks = statistics && statistics->cell_fallbacks ? &*statistics->cell_fallbacks : nullptr;
        if_else(
            fallback,
            [&] {
                index.store(0u);
                depth.store(0u);
                if (fallbacks) fallbacks->store(fallbacks->load() + 1u);
            },
            [&] {
                auto axis = [&](F origin, F direction, F a, F b) {
                    if_(direction != 0.f, [&] {
                        Var<float> face = b;
                        if_(direction < 0.f, [&] { face.store(a); });
                        result.end.store(certified_spectral_cell_exit(origin, direction, face.load(), t,
                                                                      result.end.load(), fallbacks));
                    });
                };
                axis(extract<0>(ray.origin), extract<0>(ray.direction), extract<0>(lo), extract<0>(hi));
                axis(extract<1>(ray.origin), extract<1>(ray.direction), extract<1>(lo), extract<1>(hi));
                axis(extract<2>(ray.origin), extract<2>(ray.direction), extract<2>(lo), extract<2>(hi));
            });
        const auto record = region.cell(index.load());
        // Outside a leaf certificate, the root upper covers every point and
        // a zero lower also covers the zero-density exterior.
        // The relative stencil margin accounts for rounding of normal values.
        // Subtract a separate absolute guard for flushed trilinear terms.
        Var<float> density_lower = maximum(record.density_lower - 0x1p-122f, 0.f);
        if_(fallback, [&] { density_lower.store(0.f); });
        const auto diagonal = root_diameter * exp2(-cast<float>(depth.load()));
        Var<float> rate = add_spectral_bounds(result, k, density_lower.load(), record.density_mean,
                                              record.density_upper, region.medium.density_scale, diagonal);
        raise_extinction_majorant(result, rate);
        if (includes_emission()) {
            accumulate_grid_source_bound(region, record, true, result);
            const auto source_rate = region.medium.emission_sampling_rate;
            if_((rate.load() == 0.f) & (source_rate > 0.f) & positive_spectral_bound(record.density_upper) &
                    region.has(volume_table::Emissive),
                [&] {
                    if_(positive_spectral_bound(lookup.ordinary_emission(region)), [&] { rate.store(source_rate); });
                });
        }
        raise_candidate_rate(result, rate);
    }

    void spectral_uniform_interval(const TableRegion &region, Interval &result, const SpatialSpectralLookup &lookup,
                                   const SpectralExtinctionBounds &k, F diameter) const {
        Var<float> rate = 0.f;
        if_else(
            region.has(volume_table::ExtinctionVarying),
            [&] {
                result.heterogeneous.store(true);
                rate.store(add_spectral_bounds(result, k, Float{1.f}, Float{1.f}, Float{1.f}, Float{1.f}, diameter));
            },
            [&] {
                result.homogeneous_extinction.store(result.homogeneous_extinction.load() + splat(k.upper));
                if_(positive_spectral_bound(k.upper), [&] { rate.store(maximum(k.upper, 0x1p-126f)); });
            });
        raise_extinction_majorant(result, rate);
        raise_candidate_rate(result, rate);
        const bool transport = role_ == QueryRole::Transport;
        const bool emission = includes_emission();
        if (transport) {
            if_else(
                region.has(volume_table::ScatteringVarying),
                [&] {
                    result.scattering_varying.store(true);
                    result.heterogeneous.store(true);
                },
                [&] {
                    Var<float> scattering = 0.f;
                    if_else(
                        region.has(volume_table::Material),
                        [&] {
                            const auto albedo = lookup.value(
                                [](const auto &c) { return c.albedo; },
                                [&] {
                                    return lookup.optical(table_field(region.tables, region.material().albedo).lower);
                                });
                            scattering.store(k.upper * albedo);
                        },
                        [&] { scattering.store(lookup.legacy_s(region)); });
                    const auto value = splat(scattering.load());
                    result.homogeneous_scattering.store(result.homogeneous_scattering.load() + value);
                    result.scattering_average.store(result.scattering_average.load() + value);
                });
        }
        if (emission)
            if_(region.has(volume_table::Emissive), [&] {
                const auto ordinary = lookup.ordinary_emission(region);
                const auto add_source = [&](F source) {
                    result.homogeneous_emission.store(result.homogeneous_emission.load() + splat(source));
                };
                if (!query.tables().recording.spectral_thermal) {
                    add_source(ordinary);
                    return;
                }
                Var<float> source = ordinary;
                if_(region.has(volume_table::Thermal), [&] {
                    if_else(
                        region.has(volume_table::EmissionVarying),
                        [&] {
                            result.emission_varying.store(true);
                            result.heterogeneous.store(true);
                        },
                        [&] {
                            Var<float> absorption = 0.f;
                            if_else(
                                region.has(volume_table::Material),
                                [&] {
                                    const auto albedo = lookup.value(
                                        [](const auto &c) { return c.albedo; },
                                        [&] {
                                            return lookup.optical(
                                                table_field(region.tables, region.material().albedo).lower);
                                        });
                                    absorption.store(k.upper * (1.f - albedo));
                                },
                                [&] { absorption.store(lookup.legacy_a(region)); });
                            // A nonvarying thermal field has an empty temperature grid.
                            const auto thermal = spectral_thermal_source(region, *spectral_, absorption.load(), [&] {
                                return (Float{0.f} - region.medium.temperature_offset) *
                                       region.medium.temperature_scale;
                            });
                            source.store(source.load() + thermal);
                        });
                });
                add_source(source.load());
            });
    }

    void accumulate_grid_interval(const RuntimeRayRegionGeometry &ray, F t, Interval &result) const {
        const auto &v = ray.region;
        result.heterogeneous.store(true);
        note_grid_variation(v, role_ == QueryRole::Transport, includes_emission(), result);
        const auto cell = runtime_control_cell(ray.region, ray.origin, ray.direction, t);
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
        const auto record = v.cell(cell.index.load());
        const auto hi = record.extinction_upper, lo = record.extinction_lower, mean = record.extinction_mean;
        accumulate_grid_scattering_guide(v, record, role_ == QueryRole::Transport, result);
        accumulate_grid_source_bound(v, record, includes_emission(), result);
        add_grid_extinction_bounds(result, hi, lo, mean);
        accumulate_grid_residual_control(v, cell, result);
        Var<float> rate = maximum_component(hi);
        raise_extinction_majorant(result, rate);
        if (includes_emission()) {
            const auto emission_rate = v.medium.emission_sampling_rate;
            if_((emission_rate > 0.f) & (record.density_upper > 0.f) & (rate.load() == 0.f),
                [&] { rate.store(emission_rate); });
        }
        raise_candidate_rate(result, rate);
    }
    void accumulate_uniform_interval(const RuntimeRayRegionGeometry &ray, F t, Interval &result) const {
        const auto &v = ray.region;
        const auto upper = v.extinction_upper();
        if_else(
            v.has(volume_table::ExtinctionVarying),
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
        if (spectral_) {
            if (query.tables().recording.spectral_spatial) {
                const SpatialSpectralLookup lookup(query.tables(), ray.region, *spectral_);
                const auto k = spectral_extinction_bounds(lookup, ray.region);
                const auto diameter = query.tables().spectral_diameters->read(ray.region.id);
                if_else(
                    ray.region.has(volume_table::Grid),
                    [&] { spectral_grid_interval(ray, t, result, lookup, k, diameter); },
                    [&] { spectral_uniform_interval(ray.region, result, lookup, k, diameter); });
                return;
            }
            const bool transport = role_ == QueryRole::Transport;
            const auto sample =
                spectral_medium_sample(query.tables(), ray.region, *spectral_, transport, includes_emission());
            result.homogeneous_extinction.store(result.homogeneous_extinction.load() + splat(sample.extinction));
            if (transport) {
                result.homogeneous_scattering.store(result.homogeneous_scattering.load() + splat(sample.scattering));
                result.scattering_average.store(result.scattering_average.load() + splat(sample.scattering));
            }
            if (includes_emission())
                result.homogeneous_emission.store(result.homogeneous_emission.load() + splat(sample.emission));
            return;
        }
        if_else(
            ray.region.has(volume_table::Grid), [&] { accumulate_grid_interval(ray, t, result); },
            [&] { accumulate_uniform_interval(ray, t, result); });
    }

  public:
    using MediumTraversalCursor::MediumTraversalCursor;
    Interval interval(F t, F limit) {
        if (statistics) statistics->intervals.store(statistics->intervals.load() + (1u));
        Interval result{{next_entry(t, limit)}};
        for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) { interval_region(ray, t, result); });

        // Spatial spectral rates already include every region's upper term in
        // the same order as the physical point sum, including homogeneous terms.
        if (!spectral_ || !query.tables().recording.spectral_spatial) add_homogeneous_tracking_rates(result, result);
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
           QueryRole role = QueryRole::Transport, const SpectralContext *spectral = nullptr)
        : query_(tables, aggregate, o, d, limit, medium, emission), cursor_(query_, statistics, role, spectral) {}
    Walker(const VolumeResources &volumes, V3 o, V3 d, F limit, U medium = UInt{0u}, bool emission = false,
           QueryStatistics *statistics = nullptr, QueryRole role = QueryRole::Transport,
           const SpectralContext *spectral = nullptr)
        : Walker(require_runtime_volumes(volumes).tables, require_runtime_volumes(volumes).aggregate, o, d, limit,
                 medium, emission, statistics, role, spectral) {}
    const MediumRayQuery &query() const { return query_; }
    Bool geometry_failed() const { return cursor_.geometry_failed(); }
    UInt cached_count() const { return cursor_.cached_count(); }
    Bool cache_overflow() const { return cursor_.cache_overflow(); }
    void reset() { cursor_.reset(); }
    Interval interval(F t, F end) { return cursor_.interval(t, end); }
    Coefficients coefficients(F t, Var<runes::float3> *heterogeneous = nullptr) {
        return cursor_.coefficients(t, heterogeneous);
    }
    Float3 scattering(F t) { return cursor_.scattering(t); }
    Float3 heterogeneous_extinction(F t) { return cursor_.heterogeneous_extinction(t); }
    Float3 grid_emission(F t) { return cursor_.grid_emission(t); }
};
} // namespace sowilo::dsl::volume
