#pragma once
#include "volume_query.hpp"
#include "transport/tracking_options.hpp"
#include "transport/interval.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

namespace sowilo::dsl::volume::reference {
struct RegionTraversalCursor {
    const RayRegionGeometry &geometry;
    const ReferenceVolume *const region;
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
    Bool active(Float t) const { return geometry.active(t); }
    Float density(Float t) {
        Var<float> result = 0.f;
        if_(active(t), [&] { result.store(density_at(*region, origin + scale(direction, t), reader.get())); });
        return result.load();
    }
    void interval(Float t, Interval &segment, bool include_emission) {
        const auto &v = *region;
        if_(intersects.load() & (enter.load() > t),
            [&] { segment.end.store(minimum(segment.end.load(), enter.load())); });
        if_(active(t), [&] {
            segment.end.store(minimum(segment.end.load(), exit.load()));
            if (!v.grid) {
                if (v.extinction_varying) {
                    segment.heterogeneous.store(true);
                    const Float3 upper = (v.sigma_t), lower = (v.extinction_lower);
                    const auto bound = segment.heterogeneous_extinction_bound.load() + upper;
                    const auto low = segment.heterogeneous_extinction_minimum.load() + lower;
                    segment.heterogeneous_extinction_bound.store(make_float3(next_float_up(extract<0>(bound)),
                                                                             next_float_up(extract<1>(bound)),
                                                                             next_float_up(extract<2>(bound))));
                    segment.heterogeneous_extinction_minimum.store(make_float3(
                        maximum(next_float_down(extract<0>(low)), 0.f), maximum(next_float_down(extract<1>(low)), 0.f),
                        maximum(next_float_down(extract<2>(low)), 0.f)));
                    segment.heterogeneous_extinction_average.store(segment.heterogeneous_extinction_average.load() +
                                                                   (Float3{(v.extinction_average)}));
                    segment.heterogeneous_extinction_control.store(segment.heterogeneous_extinction_control.load() +
                                                                   (Float3{(v.extinction_control)}));
                    const auto rate = maximum_component(upper);
                    if_(rate > 0.f, [&] {
                        segment.extinction_majorant.store(next_float_up(segment.extinction_majorant.load() + rate));
                        segment.candidate_rate.store(next_float_up(segment.candidate_rate.load() + rate));
                    });
                } else {
                    segment.homogeneous_extinction.store(segment.homogeneous_extinction.load() +
                                                         (Float3{(volume_extinction(v))}));
                }
                segment.scattering_average.store(segment.scattering_average.load() +
                                                 (Float3{(volume_scattering_bound(v))}));
                if (v.scattering_varying) {
                    segment.scattering_varying.store(true);
                    segment.heterogeneous.store(true);
                } else {
                    segment.homogeneous_scattering.store(
                        segment.homogeneous_scattering.load() +
                        (Float3{(v.material ? v.scattering_upper : v.sigma_s)}));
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
                                                           (Float3{(v.emission)}));
                    }
                }
            } else {
                segment.heterogeneous.store(true);
                if (volume_has_scattering(v)) segment.scattering_varying.store(true);
                if (include_emission && v.emissive) segment.emission_varying.store(true);
                Var<std::uint32_t> index = 0u;
                Var<runes::float3> lo = (v.control_bounds.min), hi = (v.control_bounds.max);
                const auto p = origin + scale(direction, t);
                // Lookup the cell immediately in front of the ray at a split plane.
                // Native devices may flush nextafter(0) to zero; keep the side
                // and forward progress representable without subnormals.
                auto forward = [](Float p, Float d) {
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
                auto end_axis = [&](Float o, Float d, Float a, Float b) {
                    const auto next = maximum(next_float_up(t), 0x1p-126f);
                    if_(d > 0.f, [&] { segment.end.store(minimum(segment.end.load(), maximum(next, (b - o) / d))); });
                    if_(d < 0.f, [&] { segment.end.store(minimum(segment.end.load(), maximum(next, (a - o) / d))); });
                };
                end_axis(extract<0>(origin), extract<0>(direction), extract<0>(lo.load()), extract<0>(hi.load()));
                end_axis(extract<1>(origin), extract<1>(direction), extract<1>(lo.load()), extract<1>(hi.load()));
                end_axis(extract<2>(origin), extract<2>(direction), extract<2>(lo.load()), extract<2>(hi.load()));

                const auto st = volume_extinction(v);
                const float extinction = std::max({st[0], st[1], st[2]});
                const auto maximum_density = bitcast<float>(extract<0>(node.load()));
                Var<runes::float3> extinction_bound = scale(Float3{(st)}, maximum_density * v.density_scale);
                Var<runes::float3> extinction_minimum =
                    scale(Float3{(st)}, bitcast<float>(extract<2>(node.load())) * v.density_scale);
                Var<runes::float3> extinction_average =
                    scale(Float3{(st)}, bitcast<float>(extract<3>(node.load())) * v.density_scale);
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
                                                     (extinction_bound.load() * Float3{(v.albedo.upper)}));
                else
                    segment.scattering_average.store(
                        segment.scattering_average.load() +
                        (scale(Float3{(v.sigma_s)},
                               bitcast<float>(extract<3>(node.load())) * v.density_scale)));
                if (include_emission && v.emissive)
                    segment.grid_source_bound.store(segment.grid_source_bound.load() +
                                                    (maximum_density * v.density_scale));
                // Keep per-channel grid bounds separate from homogeneous media
                // and emission proposals for residual transmittance tracking.
                auto add_bound = [](Float accumulated, Float value) {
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
                auto add_minimum = [](Float accumulated, Float value) {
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
};
// Owning single-region compatibility interface. Multi-region traversal keeps
// ownership in MediumRayQuery so cursor state never owns the shared geometry.
class RegionRay : public RegionTraversalCursor {
    std::unique_ptr<const RayRegionGeometry> owned_geometry_;
    explicit RegionRay(std::unique_ptr<const RayRegionGeometry> geometry)
        : RegionTraversalCursor(*geometry), owned_geometry_(std::move(geometry)) {}

  public:
    RegionRay(const ReferenceVolume &v, Float3 o, Float3 d, Float limit, UInt medium = UInt{0u})
        : RegionRay(std::make_unique<const RayRegionGeometry>(v, o, d, limit, medium)) {}
};

class MediumTraversalCursor {
    std::vector<std::unique_ptr<RegionTraversalCursor>> rays;
    bool include_emission;
    QueryStatistics *statistics;

  public:
    explicit MediumTraversalCursor(const MediumRayQuery &query, QueryStatistics *stats = nullptr,
                                   bool control = true)
        : include_emission(query.includes_emission()), statistics(stats) {
        for (const auto &ray : query.regions()) rays.push_back(std::make_unique<RegionTraversalCursor>(*ray));
    }
    // Reset mutable caches without changing the ray, emission policy, query
    // statistics, or any estimator-owned random stream/progress.
    void reset() {
        for (auto &ray : rays) ray->reset();
    }
    Interval interval(Float t, Float limit, bool control = true) {
        if (statistics) statistics->intervals.store(statistics->intervals.load() + (1u));
        Interval result{{Float{limit}}};
        for (auto &r : rays) r->interval(t, result, include_emission);

        const auto h = maximum_component(result.homogeneous_extinction.load());
        if_((result.extinction_majorant.load() > 0.f) | (h > 0.f),
            [&] { result.extinction_majorant.store(next_float_up(result.extinction_majorant.load() + h)); });
        if_((result.candidate_rate.load() > 0.f) | (h > 0.f),
            [&] { result.candidate_rate.store(next_float_up(result.candidate_rate.load() + h)); });
        return result;
    }
    Coefficients coefficients(Float t) {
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
    Float3 scattering(Float t) {
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        for (auto &r : rays) {
            const auto d = r->density(t);
            result.store(result.load() + (scattering_at(*r->region, r->origin + scale(r->direction, t), d)));
        }
        return result.load();
    }
    Float3 heterogeneous_extinction(Float t) {
        if (statistics) statistics->extinction_queries.store(statistics->extinction_queries.load() + (1u));
        Var<runes::float3> result = runes::float3{};
        for (auto &r : rays)
            if (r->region->grid || r->region->extinction_varying)
                result.store(result.load() +
                             extinction_at(*r->region, r->origin + scale(r->direction, t), r->density(t)));
        return result.load();
    }
    // Source terms not integrated analytically by homogeneous_emission.
    Float3 grid_emission(Float t) {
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
    Walker(const ReferenceVolumes &volumes, Float3 o, Float3 d, Float limit, UInt medium = UInt{0u}, bool emission = false,
           QueryStatistics *stats = nullptr, bool control = true)
        : query_(volumes, o, d, limit, medium, emission), cursor_(query_, stats, control) {}
    Walker(const Walker &) = delete;
    Walker &operator=(const Walker &) = delete;
    Walker(Walker &&) = delete;
    Walker &operator=(Walker &&) = delete;
    const MediumRayQuery &query() const { return query_; }
    void reset() { cursor_.reset(); }
    Interval interval(Float t, Float limit, bool control = true) { return cursor_.interval(t, limit, control); }
    Coefficients coefficients(Float t) { return cursor_.coefficients(t); }
    Float3 scattering(Float t) { return cursor_.scattering(t); }
    Float3 heterogeneous_extinction(Float t) { return cursor_.heterogeneous_extinction(t); }
    Float3 grid_emission(Float t) { return cursor_.grid_emission(t); }
};
} // namespace sowilo::dsl::volume::reference
