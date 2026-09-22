#pragma once
#include "volume/density_sampling.hpp"
#include "volume/tracking_options.hpp"
#include <algorithm>
#include <memory>
#include <vector>

namespace sowilo::gpu::volume {
struct Interval {
    Float end;
    Float majorant = 0.f;
    Float3 heterogeneous_extinction_bound = runes::float3{};
    Float3 heterogeneous_extinction_minimum = runes::float3{}, heterogeneous_extinction_average = runes::float3{};
    Float3 heterogeneous_extinction_control = runes::float3{};
    Float3 scattering_average = runes::float3{};
    Float grid_source_bound = 0.f;
    Float3 homogeneous_extinction = runes::float3{}, homogeneous_scattering = runes::float3{};
    Float3 homogeneous_emission = runes::float3{};
    Bool heterogeneous = false;
};
struct RegionRay {
    const GpuVolume *region;
    Float3 origin, direction;
    Float enter = 0.f, exit;
    Bool intersects = true;
    std::unique_ptr<NanoAccessor> reader;
    // Transform the direction without normalizing it: t remains world metres.
    RegionRay(const GpuVolume &v, V3 o, V3 d, F limit, UInt medium = UInt{0u}) : region(&v), origin(transformed(v.world_to_local,o,true)),
        direction(transformed(v.world_to_local,d,false)), exit(limit) {
        if (v.medium_id) intersects = medium == v.medium_id;
        const float lo[]{v.bounds.min.x,v.bounds.min.y,v.bounds.min.z}, hi[]{v.bounds.max.x,v.bounds.max.y,v.bounds.max.z};
        auto axis = [&](F p, F w, unsigned a) {
            if_else(w == 0.f, [&] { if_((p < lo[a]) | (p > hi[a]), [&] { intersects = false; }); }, [&] {
                const auto a0 = (lo[a] - p) / w, a1 = (hi[a] - p) / w;
                enter = maximum(enter, minimum(a0,a1)); exit = minimum(exit, maximum(a0,a1));
            });
        };
        if (!v.unbounded) {
            axis(extract<0>(origin),extract<0>(direction),0);
            axis(extract<1>(origin),extract<1>(direction),1);
            axis(extract<2>(origin),extract<2>(direction),2);
        }
        intersects = intersects & (exit > enter);
        if (v.grid) reader = std::make_unique<NanoAccessor>(v.density, v.root_byte);
    }
    Bool active(F t) const { return intersects & (t >= enter) & (t < exit); }
    Float density(F t) {
        Float result = 0.f;
        if_(active(t), [&] {
            if (region->grid) result = density_at(*region,origin + scale(direction,t),reader.get());
            else result = 1.f;
        });
        return result;
    }
    void interval(F t, Interval &segment, bool include_emission) {
        const auto &v = *region;
        if_(intersects & (enter > t), [&] { segment.end = minimum(segment.end,enter); });
        if_(active(t), [&] {
            segment.end = minimum(segment.end,exit);
            if (!v.grid) {
                segment.homogeneous_extinction = segment.homogeneous_extinction + Float3{to_runes(v.sigma_a + v.sigma_s)};
                segment.homogeneous_scattering = segment.homogeneous_scattering + Float3{to_runes(v.sigma_s)};
                segment.scattering_average += Float3{to_runes(v.sigma_s)};
                if (include_emission)
                    segment.homogeneous_emission = segment.homogeneous_emission + Float3{to_runes(v.emission)};
            } else {
                segment.heterogeneous = true;
                UInt index = 0u;
                Float3 lo = to_runes(v.bounds.min), hi = to_runes(v.bounds.max);
                const auto p = origin + scale(direction,t);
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
                const auto q = make_float3(forward(extract<0>(p),extract<0>(direction)),
                    forward(extract<1>(p),extract<1>(direction)), forward(extract<2>(p),extract<2>(direction)));
                auto node = v.majorants->read(index);
                while_([&] { return extract<1>(node) != 0u; }, [&] {
                    const auto mid = scale(lo + hi,.5f);
                    UInt child = 0u;
                    Float lx = extract<0>(lo), ly = extract<1>(lo), lz = extract<2>(lo);
                    Float hx = extract<0>(hi), hy = extract<1>(hi), hz = extract<2>(hi);
                    if_else(extract<0>(q) >= extract<0>(mid), [&] { child += 4u; lx = extract<0>(mid); }, [&] { hx = extract<0>(mid); });
                    if_else(extract<1>(q) >= extract<1>(mid), [&] { child += 2u; ly = extract<1>(mid); }, [&] { hy = extract<1>(mid); });
                    if_else(extract<2>(q) >= extract<2>(mid), [&] { child += 1u; lz = extract<2>(mid); }, [&] { hz = extract<2>(mid); });
                    lo = make_float3(lx,ly,lz); hi = make_float3(hx,hy,hz);
                    index = extract<1>(node) + child; node = v.majorants->read(index);
                });
                auto end_axis = [&](F o, F d, F a, F b) {
                    const auto next = maximum(next_float_up(t),0x1p-126f);
                    if_(d > 0.f, [&] { segment.end = minimum(segment.end, maximum(next,(b-o)/d)); });
                    if_(d < 0.f, [&] { segment.end = minimum(segment.end, maximum(next,(a-o)/d)); });
                };
                end_axis(extract<0>(origin),extract<0>(direction),extract<0>(lo),extract<0>(hi));
                end_axis(extract<1>(origin),extract<1>(direction),extract<1>(lo),extract<1>(hi));
                end_axis(extract<2>(origin),extract<2>(direction),extract<2>(lo),extract<2>(hi));
                const auto st = v.sigma_a + v.sigma_s;
                const float extinction = std::max({st.x,st.y,st.z});
                const auto maximum_density = bitcast<float>(extract<0>(node));
                const auto extinction_bound = scale(Float3{to_runes(st)},maximum_density * v.density_scale);
                const auto extinction_minimum = scale(Float3{to_runes(st)},bitcast<float>(extract<2>(node)) * v.density_scale);
                const auto extinction_average = scale(Float3{to_runes(st)},bitcast<float>(extract<3>(node)) * v.density_scale);
                segment.scattering_average += scale(Float3{to_runes(v.sigma_s)},bitcast<float>(extract<3>(node))*v.density_scale);
                if (include_emission && v.emissive) segment.grid_source_bound += maximum_density*v.density_scale;
                // Keep per-channel grid bounds separate from homogeneous media
                // and emission proposals for residual transmittance tracking.
                auto add_bound = [](F accumulated, F value) {
                    Float result = accumulated;
                    if_(value > 0.f, [&] { result = next_float_up(accumulated + value); });
                    return result;
                };
                segment.heterogeneous_extinction_bound = make_float3(
                    add_bound(extract<0>(segment.heterogeneous_extinction_bound),extract<0>(extinction_bound)),
                    add_bound(extract<1>(segment.heterogeneous_extinction_bound),extract<1>(extinction_bound)),
                    add_bound(extract<2>(segment.heterogeneous_extinction_bound),extract<2>(extinction_bound)));
                auto add_minimum = [](F accumulated, F value) {
                    return maximum(next_float_down(accumulated + value),0.f);
                };
                segment.heterogeneous_extinction_minimum = make_float3(
                    add_minimum(extract<0>(segment.heterogeneous_extinction_minimum),extract<0>(extinction_minimum)),
                    add_minimum(extract<1>(segment.heterogeneous_extinction_minimum),extract<1>(extinction_minimum)),
                    add_minimum(extract<2>(segment.heterogeneous_extinction_minimum),extract<2>(extinction_minimum)));
                segment.heterogeneous_extinction_average = segment.heterogeneous_extinction_average + extinction_average;
                if (!v.residual_control.empty())
                    segment.heterogeneous_extinction_control = segment.heterogeneous_extinction_control + v.residual_control->read(index);
                else segment.heterogeneous_extinction_control = segment.heterogeneous_extinction_control + extinction_minimum;
                Float bound = maximum_density * v.density_scale * extinction;
                if (v.emission_sampling_rate > 0.f)
                    if_(maximum_density > 0.f, [&] { bound = maximum(bound,v.emission_sampling_rate); });
                if_(bound > 0.f, [&] { segment.majorant = next_float_up(segment.majorant + bound); });
            }
        });
    }
};
class Walker {
    std::vector<std::unique_ptr<RegionRay>> rays;
    bool include_emission;
    TrackingStatistics *statistics;
public:
    Walker(const GpuVolumes &volumes, V3 o, V3 d, F limit, UInt medium = UInt{0u}, bool emission = false,
           TrackingStatistics *stats = nullptr)
        : include_emission(emission), statistics(stats) {
        for (const auto &v : volumes.regions) {
            const auto extinction = v.sigma_a + v.sigma_s;
            // Select resources while recording the kernel. Source-only regions
            // cannot affect visibility or free flight without emission output.
            if (!include_emission && std::max({extinction.x,extinction.y,extinction.z}) == 0.f) continue;
            rays.push_back(std::make_unique<RegionRay>(v,o,d,limit,medium));
        }
    }
    Interval interval(F t, F limit) {
        if (statistics) statistics->intervals += 1u;
        Interval result{Float{limit}};
        for (auto &r : rays) r->interval(t,result,include_emission);
        const auto h = maximum_component(result.homogeneous_extinction);
        if_((result.majorant > 0.f) | (h > 0.f), [&] { result.majorant = next_float_up(result.majorant + h); });
        return result;
    }
    Coefficients coefficients(F t) {
        if (statistics) statistics->extinction_queries += 1u;
        Coefficients result;
        for (auto &r : rays) {
            const auto d = r->density(t);
            result.extinction = result.extinction + scale(Float3{to_runes(r->region->sigma_a + r->region->sigma_s)},d);
            result.scattering = result.scattering + scale(Float3{to_runes(r->region->sigma_s)},d);
            if (include_emission && (r->region->emission.x > 0.f || r->region->emission.y > 0.f ||
                r->region->emission.z > 0.f || r->region->thermal))
                result.emission = result.emission + emission_at(*r->region,r->origin+scale(r->direction,t),d);
        }
        return result;
    }
    Float3 heterogeneous_extinction(F t) {
        if (statistics) statistics->extinction_queries += 1u;
        Float3 result = runes::float3{};
        for (auto &r : rays) if (r->region->grid)
            result = result + scale(Float3{to_runes(r->region->sigma_a + r->region->sigma_s)},r->density(t));
        return result;
    }
    Float3 grid_emission(F t) {
        if (statistics) statistics->emission_queries += 1u;
        Float3 result = runes::float3{};
        for (auto &r : rays) if (r->region->grid && r->region->emissive)
            if_(r->active(t), [&] {
                const auto density = r->density(t);
                result += emission_at(*r->region,r->origin+scale(r->direction,t),density);
            });
        return result;
    }
};
} // namespace sowilo::gpu::volume
