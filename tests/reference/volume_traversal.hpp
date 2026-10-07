#pragma once
#include "volume_query.hpp"
#include "volume/tracking_options.hpp"
#include "volume/control_polynomial.hpp"
#include "volume/interval.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

namespace sowilo::gpu::volume::reference {
struct RegionTraversalCursor {
    const RayRegionGeometry &geometry;
    const GpuVolume *const region;
    const Float3 &origin, &direction;
    const Var<float> &enter, &exit;
    const Var<bool> &intersects;
    std::unique_ptr<NanoAccessor> reader;
    Var<runes::float3> cell_low = runes::float3{}, cell_high = runes::float3{};
    Var<std::uint32_t> cell_index = 0u;
    explicit RegionTraversalCursor(const RayRegionGeometry &ray)
        : geometry(ray), region(ray.region), origin(ray.origin), direction(ray.direction), enter(ray.enter),
          exit(ray.exit), intersects(ray.intersects) {
        if (region->grid) reader = std::make_unique<NanoAccessor>(region->density, region->root_byte);
    }
    void reset() {
        if (reader) reader->reset();
        cell_low.store(runes::float3{});
        cell_high.store(runes::float3{});
        cell_index.store(0u);
    }
    Bool active(F t) const { return geometry.active(t); }
    Float density(F t) {
        Var<float> result = 0.f;
        if_(active(t), [&] { result.store(density_at(*region, origin + scale(direction, t), reader.get())); });
        return result.load();
    }
    void interval(F t, Interval &segment, bool include_emission) {
        const auto &v = *region;
        if_(intersects.load() & (enter.load() > t),
            [&] { segment.end.store(minimum(segment.end.load(), enter.load())); });
        if_(active(t), [&] {
            segment.end.store(minimum(segment.end.load(), exit.load()));
            if (!v.grid) {
                if (v.extinction_varying) {
                    segment.heterogeneous.store(true);
                    const Float3 upper = to_runes(v.sigma_t), lower = to_runes(v.extinction_lower);
                    const auto bound = segment.heterogeneous_extinction_bound.load() + upper;
                    const auto low = segment.heterogeneous_extinction_minimum.load() + lower;
                    segment.heterogeneous_extinction_bound.store(make_float3(next_float_up(extract<0>(bound)),
                                                                             next_float_up(extract<1>(bound)),
                                                                             next_float_up(extract<2>(bound))));
                    segment.heterogeneous_extinction_minimum.store(make_float3(
                        maximum(next_float_down(extract<0>(low)), 0.f), maximum(next_float_down(extract<1>(low)), 0.f),
                        maximum(next_float_down(extract<2>(low)), 0.f)));
                    segment.heterogeneous_extinction_average.store(segment.heterogeneous_extinction_average.load() +
                                                                   (Float3{to_runes(v.extinction_average)}));
                    segment.heterogeneous_extinction_control.store(segment.heterogeneous_extinction_control.load() +
                                                                   (Float3{to_runes(v.extinction_control)}));
                    const auto rate = maximum_component(upper);
                    if_(rate > 0.f, [&] {
                        segment.extinction_majorant.store(next_float_up(segment.extinction_majorant.load() + rate));
                        segment.candidate_rate.store(next_float_up(segment.candidate_rate.load() + rate));
                    });
                } else {
                    segment.homogeneous_extinction.store(segment.homogeneous_extinction.load() +
                                                         (Float3{to_runes(volume_extinction(v))}));
                }
                segment.scattering_average.store(segment.scattering_average.load() +
                                                 (Float3{to_runes(volume_scattering_bound(v))}));
                if (v.scattering_varying) {
                    segment.scattering_varying.store(true);
                    segment.heterogeneous.store(true);
                } else {
                    segment.homogeneous_scattering.store(
                        segment.homogeneous_scattering.load() +
                        (Float3{to_runes(v.material ? v.scattering_upper : v.sigma_s)}));
                }
                if (include_emission) {
                    if (v.emission_varying) {
                        segment.grid_source_bound.store(segment.grid_source_bound.load() + (1.f));
                        segment.emission_varying.store(true);
                        segment.heterogeneous.store(true);
                    } else if (v.thermal) {
                        segment.homogeneous_emission.store(segment.homogeneous_emission.load() +
                                                           (emission_at(v, origin + scale(direction, t), Float{1.f})));
                    } else {
                        segment.homogeneous_emission.store(segment.homogeneous_emission.load() +
                                                           (Float3{to_runes(v.emission)}));
                    }
                }
            } else {
                segment.heterogeneous.store(true);
                if (volume_has_scattering(v)) segment.scattering_varying.store(true);
                if (include_emission && v.emissive) segment.emission_varying.store(true);
                Var<std::uint32_t> index = 0u;
                Var<runes::float3> lo = to_runes(v.control_bounds.min), hi = to_runes(v.control_bounds.max);
                const auto p = origin + scale(direction, t);
                // Lookup the cell immediately in front of the ray at a split plane.
                // Native devices may flush nextafter(0) to zero; keep the side
                // and forward progress representable without subnormals.
                auto forward = [](F p, F d) {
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
                };
                const auto q = make_float3(forward(extract<0>(p), extract<0>(direction)),
                                           forward(extract<1>(p), extract<1>(direction)),
                                           forward(extract<2>(p), extract<2>(direction)));
                Var<runes::uint4> node = v.majorants->read(index.load());
                while_([&] { return extract<1>(node.load()) != 0u; },
                       [&] {
                           const auto mid = scale(lo.load() + hi.load(), .5f);
                           Var<std::uint32_t> child = 0u;
                           Var<float> lx = extract<0>(lo.load()), ly = extract<1>(lo.load()),
                                      lz = extract<2>(lo.load());
                           Var<float> hx = extract<0>(hi.load()), hy = extract<1>(hi.load()),
                                      hz = extract<2>(hi.load());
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
                           lo.store(make_float3(lx.load(), ly.load(), lz.load()));
                           hi.store(make_float3(hx.load(), hy.load(), hz.load()));
                           index.store(extract<1>(node.load()) + child.load());
                           node.store(v.majorants->read(index.load()));
                       });
                auto end_axis = [&](F o, F d, F a, F b) {
                    const auto next = maximum(next_float_up(t), 0x1p-126f);
                    if_(d > 0.f, [&] { segment.end.store(minimum(segment.end.load(), maximum(next, (b - o) / d))); });
                    if_(d < 0.f, [&] { segment.end.store(minimum(segment.end.load(), maximum(next, (a - o) / d))); });
                };
                end_axis(extract<0>(origin), extract<0>(direction), extract<0>(lo.load()), extract<0>(hi.load()));
                end_axis(extract<1>(origin), extract<1>(direction), extract<1>(lo.load()), extract<1>(hi.load()));
                end_axis(extract<2>(origin), extract<2>(direction), extract<2>(lo.load()), extract<2>(hi.load()));
                if (!v.trilinear_control.empty()) {
                    cell_low.store(lo.load());
                    cell_high.store(hi.load());
                    cell_index.store(index.load());
                }
                const auto st = volume_extinction(v);
                const float extinction = std::max({st.x, st.y, st.z});
                const auto maximum_density = bitcast<float>(extract<0>(node.load()));
                Var<runes::float3> extinction_bound = scale(Float3{to_runes(st)}, maximum_density * v.density_scale);
                Var<runes::float3> extinction_minimum =
                    scale(Float3{to_runes(st)}, bitcast<float>(extract<2>(node.load())) * v.density_scale);
                Var<runes::float3> extinction_average =
                    scale(Float3{to_runes(st)}, bitcast<float>(extract<3>(node.load())) * v.density_scale);
                if (v.extinction_varying) {
                    extinction_bound.store(v.composed_extinction_bounds->read(index.load() * 3u));
                    extinction_minimum.store(v.composed_extinction_bounds->read(index.load() * 3u + 1u));
                    extinction_average.store(v.composed_extinction_bounds->read(index.load() * 3u + 2u));
                }
                // A material may scatter only in a small subset of this cell.
                // Use a conservative support proxy rather than a representative
                // albedo value or an underflowed mean density.
                if (v.material)
                    segment.scattering_average.store(segment.scattering_average.load() +
                                                     (extinction_bound.load() * Float3{to_runes(v.albedo.upper)}));
                else
                    segment.scattering_average.store(
                        segment.scattering_average.load() +
                        (scale(Float3{to_runes(v.sigma_s)},
                               bitcast<float>(extract<3>(node.load())) * v.density_scale)));
                if (include_emission && v.emissive)
                    segment.grid_source_bound.store(segment.grid_source_bound.load() +
                                                    (maximum_density * v.density_scale));
                // Keep per-channel grid bounds separate from homogeneous media
                // and emission proposals for residual transmittance tracking.
                auto add_bound = [](F accumulated, F value) {
                    Var<float> result = accumulated;
                    if_(value > 0.f, [&] { result.store(next_float_up(accumulated + value)); });
                    return result.load();
                };
                segment.heterogeneous_extinction_bound.store(
                    make_float3(add_bound(extract<0>(segment.heterogeneous_extinction_bound.load()),
                                          extract<0>(extinction_bound.load())),
                                add_bound(extract<1>(segment.heterogeneous_extinction_bound.load()),
                                          extract<1>(extinction_bound.load())),
                                add_bound(extract<2>(segment.heterogeneous_extinction_bound.load()),
                                          extract<2>(extinction_bound.load()))));
                auto add_minimum = [](F accumulated, F value) {
                    return maximum(next_float_down(accumulated + value), 0.f);
                };
                segment.heterogeneous_extinction_minimum.store(
                    make_float3(add_minimum(extract<0>(segment.heterogeneous_extinction_minimum.load()),
                                            extract<0>(extinction_minimum.load())),
                                add_minimum(extract<1>(segment.heterogeneous_extinction_minimum.load()),
                                            extract<1>(extinction_minimum.load())),
                                add_minimum(extract<2>(segment.heterogeneous_extinction_minimum.load()),
                                            extract<2>(extinction_minimum.load()))));
                segment.heterogeneous_extinction_average.store(segment.heterogeneous_extinction_average.load() +
                                                               extinction_average.load());
                segment.heterogeneous_extinction_control.store(segment.heterogeneous_extinction_control.load() +
                                                               v.residual_control->read(index.load()));
                Var<float> bound = maximum_density * v.density_scale * extinction;
                if (v.extinction_varying) bound.store(maximum_component(extinction_bound.load()));
                if_(bound.load() > 0.f, [&] {
                    segment.extinction_majorant.store(next_float_up(segment.extinction_majorant.load() + bound.load()));
                });
                if (include_emission && v.emission_sampling_rate > 0.f)
                    if_((maximum_density > 0.f) & (bound.load() == 0.f),
                        [&] { bound.store(v.emission_sampling_rate); });
                if_(bound.load() > 0.f,
                    [&] { segment.candidate_rate.store(next_float_up(segment.candidate_rate.load() + bound.load())); });
            }
        });
    }
    void polynomial(F t, Interval &segment) {
        const auto &v = *region;
        if (!v.grid) {
            if (v.extinction_varying)
                if_(active(t), [&] {
                    const Float3 control = to_runes(v.extinction_control);
                    segment.polynomial.c[0].store(segment.polynomial.c[0].load() + (control));
                    // Account for separately rounded extinction/control sums
                    // when several independently placed materials overlap.
                    const auto error = scale(Float3{to_runes(v.sigma_t)}, 64.f * std::numeric_limits<float>::epsilon());
                    const auto lo =
                        segment.residual_minimum.load() + Float3{to_runes(v.extinction_lower)} - control - error;
                    const auto hi = segment.residual_maximum.load() + Float3{to_runes(v.sigma_t)} - control + error;
                    segment.residual_minimum.store(make_float3(next_float_down(extract<0>(lo)),
                                                               next_float_down(extract<1>(lo)),
                                                               next_float_down(extract<2>(lo))));
                    segment.residual_maximum.store(make_float3(
                        next_float_up(extract<0>(hi)), next_float_up(extract<1>(hi)), next_float_up(extract<2>(hi))));
                });
            return;
        }
        if (v.trilinear_control.empty()) return;
        if_(active(t), [&] {
            const auto extent = cell_high.load() - cell_low.load();
            const auto offset = origin + scale(direction, t) - cell_low.load();
            const auto delta = scale(direction, segment.polynomial.length.load());
            const auto px = extract<0>(offset) / extract<0>(extent), qx = extract<0>(delta) / extract<0>(extent);
            const auto py = extract<1>(offset) / extract<1>(extent), qy = extract<1>(delta) / extract<1>(extent);
            const auto pz = extract<2>(offset) / extract<2>(extent), qz = extract<2>(delta) / extract<2>(extent);
            auto along_y = [&](const runes::Float4 &values) {
                const auto dz0 = extract<1>(values) - extract<0>(values), dz1 = extract<3>(values) - extract<2>(values);
                const auto a0 = extract<0>(values) + dz0 * pz, a1 = dz0 * qz;
                const auto b0 = extract<2>(values) + dz1 * pz, b1 = dz1 * qz;
                return std::array<Float, 3>{Float{a0 + (b0 - a0) * py}, Float{a1 + (b1 - a1) * py + (b0 - a0) * qy},
                                            Float{(b1 - a1) * qy}};
            };
            const auto a = along_y(v.trilinear_control->read(cell_index.load() * 3u));
            const auto b = along_y(v.trilinear_control->read(cell_index.load() * 3u + 1u));
            const std::array<Float, 4> c{
                Float{a[0] + (b[0] - a[0]) * px}, Float{a[1] + (b[1] - a[1]) * px + (b[0] - a[0]) * qx},
                Float{a[2] + (b[2] - a[2]) * px + (b[1] - a[1]) * qx}, Float{(b[2] - a[2]) * qx}};
            const Float3 st = to_runes(v.extinction_varying ? v.extinction_average : volume_extinction(v));
            for (unsigned i = 0; i < 4; ++i)
                segment.polynomial.c[i].store(segment.polynomial.c[i].load() + (scale(st, c[i] * v.density_scale)));
            const auto bounds = v.trilinear_control->read(cell_index.load() * 3u + 2u);
            Var<runes::float3> lo = segment.residual_minimum.load() + scale(st, extract<0>(bounds) * v.density_scale);
            Var<runes::float3> hi = segment.residual_maximum.load() + scale(st, extract<1>(bounds) * v.density_scale);
            if (v.extinction_varying) {
                lo.store(segment.residual_minimum.load() + v.composed_residual_bounds->read(cell_index.load() * 2u));
                hi.store(segment.residual_maximum.load() +
                         v.composed_residual_bounds->read(cell_index.load() * 2u + 1u));
            }
            segment.residual_minimum.store(make_float3(next_float_down(extract<0>(lo.load())),
                                                       next_float_down(extract<1>(lo.load())),
                                                       next_float_down(extract<2>(lo.load()))));
            segment.residual_maximum.store(make_float3(next_float_up(extract<0>(hi.load())),
                                                       next_float_up(extract<1>(hi.load())),
                                                       next_float_up(extract<2>(hi.load()))));
        });
    }
};
// Owning single-region compatibility interface. Multi-region traversal keeps
// ownership in MediumRayQuery so cursor state never owns the shared geometry.
class RegionRay : public RegionTraversalCursor {
    std::unique_ptr<const RayRegionGeometry> owned_geometry_;
    explicit RegionRay(std::unique_ptr<const RayRegionGeometry> geometry)
        : RegionTraversalCursor(*geometry), owned_geometry_(std::move(geometry)) {}

  public:
    RegionRay(const GpuVolume &v, V3 o, V3 d, F limit, UInt medium = UInt{0u})
        : RegionRay(std::make_unique<const RayRegionGeometry>(v, o, d, limit, medium)) {}
};

class MediumTraversalCursor {
    std::vector<std::unique_ptr<RegionTraversalCursor>> rays;
    bool include_emission;
    TrackingStatistics *statistics;
    bool trilinear;

  public:
    explicit MediumTraversalCursor(const MediumRayQuery &query, TrackingStatistics *stats = nullptr,
                                   bool control = true)
        : include_emission(query.includes_emission()), statistics(stats), trilinear(query.trilinear() && control) {
        for (const auto &ray : query.regions()) rays.push_back(std::make_unique<RegionTraversalCursor>(*ray));
    }
    // Reset mutable caches without changing the ray, emission policy, query
    // statistics, or any estimator-owned random stream/progress.
    void reset() {
        for (auto &ray : rays) ray->reset();
    }
    Interval interval(F t, F limit, bool control = true) {
        if (statistics) statistics->intervals.store(statistics->intervals.load() + (1u));
        Interval result{Float{limit}};
        for (auto &r : rays) r->interval(t, result, include_emission);
        if (trilinear && control) {
            result.polynomial.varying = true;
            result.polynomial.begin.store(t);
            result.polynomial.length.store(result.end.load() - t);
            for (auto &r : rays) r->polynomial(t, result);
        }
        const auto h = maximum_component(result.homogeneous_extinction.load());
        if_((result.extinction_majorant.load() > 0.f) | (h > 0.f),
            [&] { result.extinction_majorant.store(next_float_up(result.extinction_majorant.load() + h)); });
        if_((result.candidate_rate.load() > 0.f) | (h > 0.f),
            [&] { result.candidate_rate.store(next_float_up(result.candidate_rate.load() + h)); });
        return result;
    }
    Coefficients coefficients(F t) {
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Coefficients result;
        for (auto &r : rays) {
            const auto d = r->density(t);
            const auto local = r->origin + scale(r->direction, t);
            const auto value = coefficients_at(*r->region, local, d, include_emission);
            result.extinction.store(result.extinction.load() + (value.extinction.load()));
            result.scattering.store(result.scattering.load() + (value.scattering.load()));
            result.absorption.store(result.absorption.load() + (value.absorption.load()));
            if (include_emission && r->region->emissive)
                result.emission.store(result.emission.load() + (value.emission.load()));
        }
        return result;
    }
    Float3 scattering(F t) {
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        for (auto &r : rays) {
            const auto d = r->density(t);
            result.store(result.load() + (scattering_at(*r->region, r->origin + scale(r->direction, t), d)));
        }
        return result.load();
    }
    Float3 heterogeneous_extinction(F t) {
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        for (auto &r : rays)
            if (r->region->grid || r->region->extinction_varying)
                result.store(result.load() +
                             extinction_at(*r->region, r->origin + scale(r->direction, t), r->density(t)));
        return result.load();
    }
    // Source terms not integrated analytically by homogeneous_emission.
    Float3 grid_emission(F t) {
        if (statistics) statistics->emission_queries.store(statistics->emission_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        for (auto &r : rays)
            if ((r->region->grid || r->region->emission_varying) && r->region->emissive)
                if_(r->active(t), [&] {
                    const auto density = r->density(t);
                    result.store(result.load() +
                                 (emission_at(*r->region, r->origin + scale(r->direction, t), density)));
                });
        return result.load();
    }
};

// Compatibility facade for existing estimators. New code can share a read-only
// query between cursors without sharing their mutable NanoVDB/control caches.
class Walker {
    MediumRayQuery query_;
    MediumTraversalCursor cursor_;

  public:
    Walker(const LegacyGpuVolumes &volumes, V3 o, V3 d, F limit, UInt medium = UInt{0u}, bool emission = false,
           TrackingStatistics *stats = nullptr, bool control = true)
        : query_(volumes, o, d, limit, medium, emission), cursor_(query_, stats, control) {}
    Walker(const Walker &) = delete;
    Walker &operator=(const Walker &) = delete;
    Walker(Walker &&) = delete;
    Walker &operator=(Walker &&) = delete;
    const MediumRayQuery &query() const { return query_; }
    void reset() { cursor_.reset(); }
    Interval interval(F t, F limit, bool control = true) { return cursor_.interval(t, limit, control); }
    Coefficients coefficients(F t) { return cursor_.coefficients(t); }
    Float3 scattering(F t) { return cursor_.scattering(t); }
    Float3 heterogeneous_extinction(F t) { return cursor_.heterogeneous_extinction(t); }
    Float3 grid_emission(F t) { return cursor_.grid_emission(t); }
};
} // namespace sowilo::gpu::volume::reference
