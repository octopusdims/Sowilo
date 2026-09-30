#pragma once
#include "volume/medium_ray_query.hpp"
#include "volume/tracking_options.hpp"
#include "volume/control_polynomial.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

namespace sowilo::gpu::volume {
struct Interval {
    Float end;
    // Pure extinction bound and actual collision/source Poisson rate are
    // distinct: source-only grids need candidates even with zero extinction.
    Float extinction_majorant = 0.f, candidate_rate = 0.f;
    // Conservative heterogeneous RGB bounds, including independently varying
    // physical fields even when no density grid exists, excluding constant terms.
    Float3 heterogeneous_extinction_bound = runes::float3{};
    Float3 heterogeneous_extinction_minimum = runes::float3{}, heterogeneous_extinction_average = runes::float3{};
    Float3 heterogeneous_extinction_control = runes::float3{};
    ControlPolynomial polynomial;
    Float3 residual_minimum = runes::float3{}, residual_maximum = runes::float3{};
    // Importance/support proxies, never substitutes for physical coefficients.
    Float3 scattering_average = runes::float3{};
    // Source proposal includes density grids and material-varying homogeneous
    // emission. This proxy only establishes support, never replaces emission.
    Float grid_source_bound = 0.f;
    Float3 homogeneous_extinction = runes::float3{}, homogeneous_scattering = runes::float3{};
    Float3 homogeneous_emission = runes::float3{};
    Bool heterogeneous = false;
    Bool scattering_varying = false, emission_varying = false;
};
struct RegionTraversalCursor {
    const RayRegionGeometry &geometry;
    const GpuVolume *const region;
    const Float3 &origin, &direction;
    const Float &enter, &exit;
    const Bool &intersects;
    std::unique_ptr<NanoAccessor> reader;
    Float3 cell_low = runes::float3{}, cell_high = runes::float3{};
    UInt cell_index = 0u;
    explicit RegionTraversalCursor(const RayRegionGeometry &ray)
        : geometry(ray), region(ray.region), origin(ray.origin), direction(ray.direction), enter(ray.enter),
          exit(ray.exit), intersects(ray.intersects) {
        if (region->grid) reader = std::make_unique<NanoAccessor>(region->density, region->root_byte);
    }
    void reset() {
        if (reader) reader->reset();
        cell_low = cell_high = runes::float3{};
        cell_index = 0u;
    }
    Bool active(F t) const { return geometry.active(t); }
    Float density(F t) {
        Float result = 0.f;
        if_(active(t), [&] { result = density_at(*region, origin + scale(direction, t), reader.get()); });
        return result;
    }
    void interval(F t, Interval &segment, bool include_emission) {
        const auto &v = *region;
        if_(intersects & (enter > t), [&] { segment.end = minimum(segment.end, enter); });
        if_(active(t), [&] {
            segment.end = minimum(segment.end, exit);
            if (!v.grid) {
                if (v.extinction_varying) {
                    segment.heterogeneous = true;
                    const Float3 upper = to_runes(v.sigma_t), lower = to_runes(v.extinction_lower);
                    const auto bound = segment.heterogeneous_extinction_bound + upper;
                    const auto low = segment.heterogeneous_extinction_minimum + lower;
                    segment.heterogeneous_extinction_bound = make_float3(next_float_up(extract<0>(bound)),
                        next_float_up(extract<1>(bound)), next_float_up(extract<2>(bound)));
                    segment.heterogeneous_extinction_minimum = make_float3(maximum(next_float_down(extract<0>(low)), 0.f),
                        maximum(next_float_down(extract<1>(low)), 0.f), maximum(next_float_down(extract<2>(low)), 0.f));
                    segment.heterogeneous_extinction_average += Float3{to_runes(v.extinction_average)};
                    segment.heterogeneous_extinction_control += Float3{to_runes(v.extinction_control)};
                    const auto rate = maximum_component(upper);
                    if_(rate > 0.f, [&] {
                        segment.extinction_majorant = next_float_up(segment.extinction_majorant + rate);
                        segment.candidate_rate = next_float_up(segment.candidate_rate + rate);
                    });
                } else {
                    segment.homogeneous_extinction += Float3{to_runes(volume_extinction(v))};
                }
                segment.scattering_average += Float3{to_runes(volume_scattering_bound(v))};
                if (v.scattering_varying) {
                    segment.scattering_varying = true;
                    segment.heterogeneous = true;
                } else {
                    segment.homogeneous_scattering += Float3{to_runes(v.material ? v.scattering_upper : v.sigma_s)};
                }
                if (include_emission) {
                    if (v.emission_varying) {
                        segment.grid_source_bound += 1.f;
                        segment.emission_varying = true;
                        segment.heterogeneous = true;
                    } else if (v.thermal) {
                        segment.homogeneous_emission += emission_at(v, origin + scale(direction, t), Float{1.f});
                    } else {
                        segment.homogeneous_emission += Float3{to_runes(v.emission)};
                    }
                }
            } else {
                segment.heterogeneous = true;
                if (volume_has_scattering(v))
                    segment.scattering_varying = true;
                if (include_emission && v.emissive) segment.emission_varying = true;
                UInt index = 0u;
                Float3 lo = to_runes(v.control_bounds.min), hi = to_runes(v.control_bounds.max);
                const auto p = origin + scale(direction, t);
                // Lookup the cell immediately in front of the ray at a split plane.
                // Native devices may flush nextafter(0) to zero; keep the side
                // and forward progress representable without subnormals.
                auto forward = [](F p, F d) {
                    Float q = p;
                    if_(d > 0.f, [&] {
                        q = next_float_up(q);
                        if_(q == 0.f, [&] { q = 0x1p-126f; });
                    });
                    if_(d < 0.f, [&] {
                        q = next_float_down(q);
                        if_(q == 0.f, [&] { q = -0x1p-126f; });
                    });
                    return q;
                };
                const auto q = make_float3(forward(extract<0>(p), extract<0>(direction)),
                                           forward(extract<1>(p), extract<1>(direction)),
                                           forward(extract<2>(p), extract<2>(direction)));
                auto node = v.majorants->read(index);
                while_([&] { return extract<1>(node) != 0u; },
                       [&] {
                           const auto mid = scale(lo + hi, .5f);
                           UInt child = 0u;
                           Float lx = extract<0>(lo), ly = extract<1>(lo), lz = extract<2>(lo);
                           Float hx = extract<0>(hi), hy = extract<1>(hi), hz = extract<2>(hi);
                           if_else(
                               extract<0>(q) >= extract<0>(mid),
                               [&] {
                                   child += 4u;
                                   lx = extract<0>(mid);
                               },
                               [&] { hx = extract<0>(mid); });
                           if_else(
                               extract<1>(q) >= extract<1>(mid),
                               [&] {
                                   child += 2u;
                                   ly = extract<1>(mid);
                               },
                               [&] { hy = extract<1>(mid); });
                           if_else(
                               extract<2>(q) >= extract<2>(mid),
                               [&] {
                                   child += 1u;
                                   lz = extract<2>(mid);
                               },
                               [&] { hz = extract<2>(mid); });
                           lo = make_float3(lx, ly, lz);
                           hi = make_float3(hx, hy, hz);
                           index = extract<1>(node) + child;
                           node = v.majorants->read(index);
                       });
                auto end_axis = [&](F o, F d, F a, F b) {
                    const auto next = maximum(next_float_up(t), 0x1p-126f);
                    if_(d > 0.f, [&] { segment.end = minimum(segment.end, maximum(next, (b - o) / d)); });
                    if_(d < 0.f, [&] { segment.end = minimum(segment.end, maximum(next, (a - o) / d)); });
                };
                end_axis(extract<0>(origin), extract<0>(direction), extract<0>(lo), extract<0>(hi));
                end_axis(extract<1>(origin), extract<1>(direction), extract<1>(lo), extract<1>(hi));
                end_axis(extract<2>(origin), extract<2>(direction), extract<2>(lo), extract<2>(hi));
                if (!v.trilinear_control.empty()) {
                    cell_low = lo;
                    cell_high = hi;
                    cell_index = index;
                }
                const auto st = volume_extinction(v);
                const float extinction = std::max({st.x, st.y, st.z});
                const auto maximum_density = bitcast<float>(extract<0>(node));
                Float3 extinction_bound = scale(Float3{to_runes(st)}, maximum_density * v.density_scale);
                Float3 extinction_minimum =
                    scale(Float3{to_runes(st)}, bitcast<float>(extract<2>(node)) * v.density_scale);
                Float3 extinction_average =
                    scale(Float3{to_runes(st)}, bitcast<float>(extract<3>(node)) * v.density_scale);
                if (v.extinction_varying) {
                    extinction_bound = v.composed_extinction_bounds->read(index * 3u);
                    extinction_minimum = v.composed_extinction_bounds->read(index * 3u + 1u);
                    extinction_average = v.composed_extinction_bounds->read(index * 3u + 2u);
                }
                // A material may scatter only in a small subset of this cell.
                // Use a conservative support proxy rather than a representative
                // albedo value or an underflowed mean density.
                if (v.material)
                    segment.scattering_average += extinction_bound * Float3{to_runes(v.albedo.upper)};
                else
                    segment.scattering_average +=
                        scale(Float3{to_runes(v.sigma_s)}, bitcast<float>(extract<3>(node)) * v.density_scale);
                if (include_emission && v.emissive) segment.grid_source_bound += maximum_density * v.density_scale;
                // Keep per-channel grid bounds separate from homogeneous media
                // and emission proposals for residual transmittance tracking.
                auto add_bound = [](F accumulated, F value) {
                    Float result = accumulated;
                    if_(value > 0.f, [&] { result = next_float_up(accumulated + value); });
                    return result;
                };
                segment.heterogeneous_extinction_bound = make_float3(
                    add_bound(extract<0>(segment.heterogeneous_extinction_bound), extract<0>(extinction_bound)),
                    add_bound(extract<1>(segment.heterogeneous_extinction_bound), extract<1>(extinction_bound)),
                    add_bound(extract<2>(segment.heterogeneous_extinction_bound), extract<2>(extinction_bound)));
                auto add_minimum = [](F accumulated, F value) {
                    return maximum(next_float_down(accumulated + value), 0.f);
                };
                segment.heterogeneous_extinction_minimum = make_float3(
                    add_minimum(extract<0>(segment.heterogeneous_extinction_minimum), extract<0>(extinction_minimum)),
                    add_minimum(extract<1>(segment.heterogeneous_extinction_minimum), extract<1>(extinction_minimum)),
                    add_minimum(extract<2>(segment.heterogeneous_extinction_minimum), extract<2>(extinction_minimum)));
                segment.heterogeneous_extinction_average =
                    segment.heterogeneous_extinction_average + extinction_average;
                segment.heterogeneous_extinction_control =
                    segment.heterogeneous_extinction_control + v.residual_control->read(index);
                Float bound = maximum_density * v.density_scale * extinction;
                if (v.extinction_varying) bound = maximum_component(extinction_bound);
                if_(bound > 0.f,
                    [&] { segment.extinction_majorant = next_float_up(segment.extinction_majorant + bound); });
                if (include_emission && v.emission_sampling_rate > 0.f)
                    if_((maximum_density > 0.f) & (bound == 0.f), [&] { bound = v.emission_sampling_rate; });
                if_(bound > 0.f, [&] { segment.candidate_rate = next_float_up(segment.candidate_rate + bound); });
            }
        });
    }
    void polynomial(F t, Interval &segment) {
        const auto &v = *region;
        if (!v.grid) {
            if (v.extinction_varying)
                if_(active(t), [&] {
                    const Float3 control = to_runes(v.extinction_control);
                    segment.polynomial.c[0] += control;
                    // Account for separately rounded extinction/control sums
                    // when several independently placed materials overlap.
                    const auto error = scale(Float3{to_runes(v.sigma_t)},
                                             64.f * std::numeric_limits<float>::epsilon());
                    const auto lo = segment.residual_minimum + Float3{to_runes(v.extinction_lower)} - control - error;
                    const auto hi = segment.residual_maximum + Float3{to_runes(v.sigma_t)} - control + error;
                    segment.residual_minimum = make_float3(next_float_down(extract<0>(lo)),
                        next_float_down(extract<1>(lo)), next_float_down(extract<2>(lo)));
                    segment.residual_maximum = make_float3(next_float_up(extract<0>(hi)),
                        next_float_up(extract<1>(hi)), next_float_up(extract<2>(hi)));
                });
            return;
        }
        if (v.trilinear_control.empty()) return;
        if_(active(t), [&] {
            const auto extent = cell_high - cell_low;
            const auto offset = origin + scale(direction, t) - cell_low;
            const auto delta = scale(direction, segment.polynomial.length);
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
            const auto a = along_y(v.trilinear_control->read(cell_index * 3u));
            const auto b = along_y(v.trilinear_control->read(cell_index * 3u + 1u));
            const std::array<Float, 4> c{
                Float{a[0] + (b[0] - a[0]) * px}, Float{a[1] + (b[1] - a[1]) * px + (b[0] - a[0]) * qx},
                Float{a[2] + (b[2] - a[2]) * px + (b[1] - a[1]) * qx}, Float{(b[2] - a[2]) * qx}};
            const Float3 st = to_runes(v.extinction_varying ? v.extinction_average : volume_extinction(v));
            for (unsigned i = 0; i < 4; ++i) segment.polynomial.c[i] += scale(st, c[i] * v.density_scale);
            const auto bounds = v.trilinear_control->read(cell_index * 3u + 2u);
            Float3 lo = segment.residual_minimum + scale(st, extract<0>(bounds) * v.density_scale);
            Float3 hi = segment.residual_maximum + scale(st, extract<1>(bounds) * v.density_scale);
            if (v.extinction_varying) {
                lo = segment.residual_minimum + v.composed_residual_bounds->read(cell_index * 2u);
                hi = segment.residual_maximum + v.composed_residual_bounds->read(cell_index * 2u + 1u);
            }
            segment.residual_minimum = make_float3(next_float_down(extract<0>(lo)), next_float_down(extract<1>(lo)),
                                                   next_float_down(extract<2>(lo)));
            segment.residual_maximum = make_float3(next_float_up(extract<0>(hi)), next_float_up(extract<1>(hi)),
                                                   next_float_up(extract<2>(hi)));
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
        if (statistics) statistics->intervals += 1u;
        Interval result{Float{limit}};
        for (auto &r : rays) r->interval(t, result, include_emission);
        if (trilinear && control) {
            result.polynomial.varying = true;
            result.polynomial.begin = t;
            result.polynomial.length = result.end - t;
            for (auto &r : rays) r->polynomial(t, result);
        }
        const auto h = maximum_component(result.homogeneous_extinction);
        if_((result.extinction_majorant > 0.f) | (h > 0.f),
            [&] { result.extinction_majorant = next_float_up(result.extinction_majorant + h); });
        if_((result.candidate_rate > 0.f) | (h > 0.f),
            [&] { result.candidate_rate = next_float_up(result.candidate_rate + h); });
        return result;
    }
    Coefficients coefficients(F t) {
        if (statistics) statistics->extinction_queries += 1u;
        Coefficients result;
        for (auto &r : rays) {
            const auto d = r->density(t);
            const auto local = r->origin + scale(r->direction, t);
            const auto value = coefficients_at(*r->region, local, d, include_emission);
            result.extinction += value.extinction;
            result.scattering += value.scattering;
            result.absorption += value.absorption;
            if (include_emission && r->region->emissive) result.emission += value.emission;
        }
        return result;
    }
    Float3 scattering(F t) {
        if (statistics) statistics->extinction_queries += 1u;
        Float3 result = runes::float3{};
        for (auto &r : rays) {
            const auto d = r->density(t);
            result += scattering_at(*r->region, r->origin + scale(r->direction, t), d);
        }
        return result;
    }
    Float3 heterogeneous_extinction(F t) {
        if (statistics) statistics->extinction_queries += 1u;
        Float3 result = runes::float3{};
        for (auto &r : rays)
            if (r->region->grid || r->region->extinction_varying)
                result = result + extinction_at(*r->region, r->origin + scale(r->direction, t), r->density(t));
        return result;
    }
    // Source terms not integrated analytically by homogeneous_emission.
    Float3 grid_emission(F t) {
        if (statistics) statistics->emission_queries += 1u;
        Float3 result = runes::float3{};
        for (auto &r : rays)
            if ((r->region->grid || r->region->emission_varying) && r->region->emissive)
                if_(r->active(t), [&] {
                    const auto density = r->density(t);
                    result += emission_at(*r->region, r->origin + scale(r->direction, t), density);
                });
        return result;
    }
};

// Compatibility facade for existing estimators. New code can share a read-only
// query between cursors without sharing their mutable NanoVDB/control caches.
class Walker {
    MediumRayQuery query_;
    MediumTraversalCursor cursor_;

  public:
    Walker(const GpuVolumes &volumes, V3 o, V3 d, F limit, UInt medium = UInt{0u}, bool emission = false,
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
} // namespace sowilo::gpu::volume
