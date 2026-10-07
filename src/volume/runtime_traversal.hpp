#pragma once
#include "volume/runtime_medium_query.hpp"
#include "volume/interval.hpp"
#include "volume/tracking_options.hpp"
#include <utility>
#include <stdexcept>

namespace sowilo::gpu::volume {
// These wrappers remove only flags absent from every uploaded region.
// Conservative manual summaries record the original runtime branch.
template <class Visitor>
inline void runtime_if_region_capability(const TableRegion &region, unsigned mask, Visitor &&visitor) {
    if (region.tables.recording.may_have_region(mask)) if_(region.has(mask), std::forward<Visitor>(visitor));
}
template <class Visitor, class Fallback>
inline void runtime_region_capability_branch(const TableRegion &region, unsigned mask, Visitor &&visitor,
                                             Fallback &&fallback) {
    if (region.tables.recording.may_have_region(mask))
        if_else(region.has(mask), std::forward<Visitor>(visitor), std::forward<Fallback>(fallback));
    else
        fallback();
}
struct RuntimeControlCell {
    Var<std::uint32_t> index = 0u;
    Var<runes::float3> lower = runes::float3{}, upper = runes::float3{};
};
inline Float runtime_forward(F p, F d) {
    Var<float> q = p;
    if_(d > 0.f, [&] {
        q.store(next_float_up(q.load()));
        if_(q.load() == 0.f, [&] { q.store(0x1p-126f); });
    });
    if_(d < 0.f, [&] {
        q.store(next_float_down(q.load()));
        if_(q.load() == 0.f, [&] { q.store(-0x1p-126f); });
    });
    return q.load();
}
inline RuntimeControlCell runtime_control_cell(const RuntimeRayRegionGeometry &ray, F t) {
    RuntimeControlCell result;
    result.lower.store(xyz(ray.region.value(8)));
    result.upper.store(xyz(ray.region.value(9)));
    const auto p = ray.local(t);
    const auto q = make_float3(runtime_forward(extract<0>(p), extract<0>(ray.direction)),
                               runtime_forward(extract<1>(p), extract<1>(ray.direction)),
                               runtime_forward(extract<2>(p), extract<2>(ray.direction)));
    Var<runes::uint4> node = ray.region.cell(result.index.load());
    while_([&] { return extract<0>(node.load()) != 0u; },
           [&] {
               const auto mid = scale(result.lower.load() + result.upper.load(), .5f);
               Var<std::uint32_t> child = 0u;
               Var<float> lx = extract<0>(result.lower.load()), ly = extract<1>(result.lower.load()),
                          lz = extract<2>(result.lower.load());
               Var<float> hx = extract<0>(result.upper.load()), hy = extract<1>(result.upper.load()),
                          hz = extract<2>(result.upper.load());
               if_else(
                   extract<0>(q) >= extract<0>(mid),
                   [&] {
                       child.store(child.load() + (4u));
                       lx.store(extract<0>(mid));
                   },
                   [&] { hx.store(extract<0>(mid)); });
               if_else(
                   extract<1>(q) >= extract<1>(mid),
                   [&] {
                       child.store(child.load() + (2u));
                       ly.store(extract<1>(mid));
                   },
                   [&] { hy.store(extract<1>(mid)); });
               if_else(
                   extract<2>(q) >= extract<2>(mid),
                   [&] {
                       child.store(child.load() + (1u));
                       lz.store(extract<2>(mid));
                   },
                   [&] { hz.store(extract<2>(mid)); });
               result.lower.store(make_float3(lx.load(), ly.load(), lz.load()));
               result.upper.store(make_float3(hx.load(), hy.load(), hz.load()));
               result.index.store(extract<0>(node.load()) + child.load());
               node.store(ray.region.cell(result.index.load()));
           });
    return result;
}
inline Float3 runtime_add_upper(V3 a, V3 b) {
    auto component = [](F x, F y) {
        Var<float> result = x;
        if_(y > 0.f, [&] { result.store(next_float_up(x + y)); });
        return result.load();
    };
    return make_float3(component(extract<0>(a), extract<0>(b)), component(extract<1>(a), extract<1>(b)),
                       component(extract<2>(a), extract<2>(b)));
}
inline Float3 runtime_add_lower(V3 a, V3 b) {
    return make_float3(maximum(next_float_down(extract<0>(a) + extract<0>(b)), 0.f),
                       maximum(next_float_down(extract<1>(a) + extract<1>(b)), 0.f),
                       maximum(next_float_down(extract<2>(a) + extract<2>(b)), 0.f));
}
inline Float3 runtime_add_signed(V3 a, V3 b, bool upper) {
    const auto sum = a + b;
    if (upper)
        return make_float3(next_float_up(extract<0>(sum)), next_float_up(extract<1>(sum)),
                           next_float_up(extract<2>(sum)));
    return make_float3(next_float_down(extract<0>(sum)), next_float_down(extract<1>(sum)),
                       next_float_down(extract<2>(sum)));
}

class RuntimeTraversalCursor {
    const RuntimeMediumRayQuery &query;
    RuntimeRayQueryState state_;
    QueryRole role_;
    bool includes_emission() const { return role_ == QueryRole::Transport && query.includes_emission(); }
    void require_transport() const {
        if (role_ != QueryRole::Transport)
            throw std::logic_error("transport coefficients requested from an extinction-only cursor");
    }
    TrackingStatistics *statistics;
    bool trilinear;
    void interval_region(const RuntimeRayRegionGeometry &ray, F t, Interval &result) const {
        const auto &v = ray.region;
        result.end.store(minimum(result.end.load(), ray.exit.load()));
        runtime_region_capability_branch(
            v, volume_table::Grid,
            [&] {
                result.heterogeneous.store(true);
                if (role_ == QueryRole::Transport)
                    runtime_if_region_capability(v, volume_table::ScatteringSupport,
                                                 [&] { result.scattering_varying.store(true); });
                if (includes_emission())
                    runtime_if_region_capability(v, volume_table::Emissive,
                                                 [&] { result.emission_varying.store(true); });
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
                const auto hi = v.cell_value(cell.index.load(), 0), lo = v.cell_value(cell.index.load(), 1),
                           mean = v.cell_value(cell.index.load(), 2);
                if (role_ == QueryRole::Transport) {
                    Var<runes::float3> guide = scale(xyz(v.value(11)), extract<3>(mean) * extract<3>(v.value(3)));
                    runtime_if_region_capability(v, volume_table::Material, [&] {
                        guide.store(xyz(hi) * runtime_field_upper(v.tables, extract<1>(v.material())));
                    });
                    result.scattering_average.store(result.scattering_average.load() + (guide.load()));
                }
                if (includes_emission())
                    runtime_if_region_capability(v, volume_table::Emissive, [&] {
                        result.grid_source_bound.store(result.grid_source_bound.load() +
                                                       (extract<3>(hi) * extract<3>(v.value(3))));
                    });
                result.heterogeneous_extinction_bound.store(
                    runtime_add_upper(result.heterogeneous_extinction_bound.load(), xyz(hi)));
                result.heterogeneous_extinction_minimum.store(
                    runtime_add_lower(result.heterogeneous_extinction_minimum.load(), xyz(lo)));
                result.heterogeneous_extinction_average.store(result.heterogeneous_extinction_average.load() +
                                                              (xyz(mean)));
                result.heterogeneous_extinction_control.store(result.heterogeneous_extinction_control.load() +
                                                              (xyz(v.cell_value(cell.index.load(), 3))));
                Var<float> rate = maximum_component(xyz(hi));
                if_(rate.load() > 0.f, [&] {
                    result.extinction_majorant.store(next_float_up(result.extinction_majorant.load() + rate.load()));
                });
                if (includes_emission()) {
                    const auto emission_rate = extract<3>(v.value(4));
                    if_((emission_rate > 0.f) & (extract<3>(hi) > 0.f) & (rate.load() == 0.f),
                        [&] { rate.store(emission_rate); });
                }
                if_(rate.load() > 0.f,
                    [&] { result.candidate_rate.store(next_float_up(result.candidate_rate.load() + rate.load())); });
            },
            [&] {
                const auto upper = v.extinction_upper();
                runtime_region_capability_branch(
                    v, volume_table::ExtinctionVarying,
                    [&] {
                        result.heterogeneous.store(true);
                        result.heterogeneous_extinction_bound.store(
                            runtime_add_upper(result.heterogeneous_extinction_bound.load(), upper));
                        result.heterogeneous_extinction_minimum.store(
                            runtime_add_lower(result.heterogeneous_extinction_minimum.load(), v.extinction_lower()));
                        result.heterogeneous_extinction_average.store(result.heterogeneous_extinction_average.load() +
                                                                      (xyz(v.cell_value(UInt{0u}, 2))));
                        result.heterogeneous_extinction_control.store(result.heterogeneous_extinction_control.load() +
                                                                      (xyz(v.cell_value(UInt{0u}, 3))));
                        const auto rate = maximum_component(upper);
                        if_(rate > 0.f, [&] {
                            result.extinction_majorant.store(next_float_up(result.extinction_majorant.load() + rate));
                            result.candidate_rate.store(next_float_up(result.candidate_rate.load() + rate));
                        });
                    },
                    [&] {
                        result.homogeneous_extinction.store(result.homogeneous_extinction.load() +
                                                            (v.extinction_proxy()));
                    });
                if (role_ == QueryRole::Transport) {
                    Var<runes::float3> scattering = xyz(v.value(11));
                    runtime_if_region_capability(v, volume_table::Material, [&] {
                        Var<runes::float3> extinction = v.extinction_proxy();
                        runtime_if_region_capability(v, volume_table::ExtinctionVarying,
                                                     [&] { extinction.store(upper); });
                        // A conservative bound is a support proxy, not the physical
                        // coefficient of the constant functional integral.
                        scattering.store(extinction.load() * runtime_field_upper(v.tables, extract<1>(v.material())));
                    });
                    result.scattering_average.store(result.scattering_average.load() + (scattering.load()));
                    runtime_region_capability_branch(
                        v, volume_table::ScatteringVarying,
                        [&] {
                            result.scattering_varying.store(true);
                            result.heterogeneous.store(true);
                        },
                        [&] {
                            result.homogeneous_scattering.store(result.homogeneous_scattering.load() +
                                                                (scattering.load()));
                        });
                }
                if (includes_emission()) {
                    runtime_region_capability_branch(
                        v, volume_table::EmissionVarying,
                        [&] {
                            result.grid_source_bound.store(result.grid_source_bound.load() + (1.f));
                            result.emission_varying.store(true);
                            result.heterogeneous.store(true);
                        },
                        [&] {
                            runtime_region_capability_branch(
                                v, volume_table::Thermal,
                                [&] {
                                    result.homogeneous_emission.store(
                                        result.homogeneous_emission.load() +
                                        (runtime_coefficients(v, ray.local(t), Float{1.f}).emission.load()));
                                },
                                [&] {
                                    result.homogeneous_emission.store(result.homogeneous_emission.load() +
                                                                      (xyz(v.value(12))));
                                });
                        });
                }
            });
    }
    void polynomial_region(const RuntimeRayRegionGeometry &ray, F t, Interval &result) const {
        const auto &v = ray.region;
        runtime_region_capability_branch(
            v, volume_table::Grid,
            [&] {
                runtime_if_region_capability(v, volume_table::TrilinearControl, [&] {
                    const auto cell = runtime_control_cell(ray, t);
                    const auto extent = cell.upper.load() - cell.lower.load(),
                               offset = ray.local(t) - cell.lower.load();
                    const auto delta = scale(ray.direction, result.polynomial.length.load());
                    const auto px = extract<0>(offset) / extract<0>(extent),
                               qx = extract<0>(delta) / extract<0>(extent);
                    const auto py = extract<1>(offset) / extract<1>(extent),
                               qy = extract<1>(delta) / extract<1>(extent);
                    const auto pz = extract<2>(offset) / extract<2>(extent),
                               qz = extract<2>(delta) / extract<2>(extent);
                    auto along_y = [&](V4 values) {
                        const auto dz0 = extract<1>(values) - extract<0>(values),
                                   dz1 = extract<3>(values) - extract<2>(values);
                        const auto a0 = extract<0>(values) + dz0 * pz, a1 = dz0 * qz;
                        const auto b0 = extract<2>(values) + dz1 * pz, b1 = dz1 * qz;
                        return std::array<Float, 3>{Float{a0 + (b0 - a0) * py},
                                                    Float{a1 + (b1 - a1) * py + (b0 - a0) * qy}, Float{(b1 - a1) * qy}};
                    };
                    const auto a = along_y(v.cell_value(cell.index.load(), 6)),
                               b = along_y(v.cell_value(cell.index.load(), 7));
                    const std::array<Float, 4> c{
                        Float{a[0] + (b[0] - a[0]) * px}, Float{a[1] + (b[1] - a[1]) * px + (b[0] - a[0]) * qx},
                        Float{a[2] + (b[2] - a[2]) * px + (b[1] - a[1]) * qx}, Float{(b[2] - a[2]) * qx}};
                    const auto proxy = v.extinction_proxy();
                    const auto density_scale = extract<3>(v.value(3));
                    for (unsigned i = 0; i < 4; ++i)
                        result.polynomial.c[i].store(result.polynomial.c[i].load() +
                                                     (scale(proxy, c[i] * density_scale)));
                    result.residual_minimum.store(runtime_add_signed(result.residual_minimum.load(),
                                                                     xyz(v.cell_value(cell.index.load(), 4)), false));
                    result.residual_maximum.store(runtime_add_signed(result.residual_maximum.load(),
                                                                     xyz(v.cell_value(cell.index.load(), 5)), true));
                });
            },
            [&] {
                runtime_if_region_capability(v, volume_table::ExtinctionVarying, [&] {
                    result.polynomial.c[0].store(result.polynomial.c[0].load() + (xyz(v.cell_value(UInt{0u}, 3))));
                    result.residual_minimum.store(
                        runtime_add_signed(result.residual_minimum.load(), xyz(v.cell_value(UInt{0u}, 4)), false));
                    result.residual_maximum.store(
                        runtime_add_signed(result.residual_maximum.load(), xyz(v.cell_value(UInt{0u}, 5)), true));
                });
            });
    }

  public:
    explicit RuntimeTraversalCursor(const RuntimeMediumRayQuery &q, TrackingStatistics *stats = nullptr,
                                    bool control = true, QueryRole role = QueryRole::Transport)
        : query(q), state_(q, role, true), role_(role), statistics(stats), trilinear(q.trilinear() && control) {}
    RuntimeTraversalCursor(RuntimeMediumRayQuery &&, TrackingStatistics * = nullptr, bool = true,
                           QueryRole = QueryRole::Transport) = delete;
    RuntimeTraversalCursor(const RuntimeMediumRayQuery &&, TrackingStatistics * = nullptr, bool = true,
                           QueryRole = QueryRole::Transport) = delete;
    RuntimeTraversalCursor(const RuntimeTraversalCursor &) = delete;
    RuntimeTraversalCursor &operator=(const RuntimeTraversalCursor &) = delete;
    RuntimeRayQueryState &state() { return state_; }
    const RuntimeRayQueryState &state() const { return state_; }
    void reset() { state_.reset(); }
    Interval interval(F t, F limit, bool control = true) {
        if (statistics) statistics->intervals.store(statistics->intervals.load() + (1u));
        Interval result{state_.next_entry(t, limit)};
        state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) { interval_region(ray, t, result); });
        if (trilinear && control) {
            result.polynomial.varying = true;
            result.polynomial.begin.store(t);
            result.polynomial.length.store(result.end.load() - t);
            state_.for_each_active(t, [&](const RuntimeRayRegionGeometry &ray) { polynomial_region(ray, t, result); });
        }
        const auto h = maximum_component(result.homogeneous_extinction.load());
        if_((result.extinction_majorant.load() > 0.f) | (h > 0.f),
            [&] { result.extinction_majorant.store(next_float_up(result.extinction_majorant.load() + h)); });
        if_((result.candidate_rate.load() > 0.f) | (h > 0.f),
            [&] { result.candidate_rate.store(next_float_up(result.candidate_rate.load() + h)); });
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
                  U medium = UInt{0u}, bool emission = false, TrackingStatistics *statistics = nullptr,
                  bool control = true, bool trilinear = false, QueryRole role = QueryRole::Transport)
        : query_(tables, aggregate, o, d, limit, medium, emission, trilinear),
          cursor_(query_, statistics, control, role) {}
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
