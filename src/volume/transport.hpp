#pragma once
#include "core/runes.hpp"
#include "volume/gpu_volumes.hpp"
#include "volume/nano_reader.hpp"
#include "sampling/pcg.hpp"
#include "sampling/pdf.hpp"
#include <memory>

namespace sowilo::gpu::volume {
inline Float random(UInt &state) {
    return cast<float>(sampling::pcg_step(state) >> 8u) * 0x1p-24f;
}
inline Float3 transformed(const Mat4 &m, V3 p, bool point) {
    auto row = [&](unsigned r) {
        auto v = extract<0>(p) * m(r,0) + extract<1>(p) * m(r,1) + extract<2>(p) * m(r,2);
        if (point) v = v + m(r,3);
        return v;
    };
    return make_float3(row(0), row(1), row(2));
}
inline Float3 exponential(V3 extinction, F distance) {
    return make_float3(exp(-extract<0>(extinction) * distance), exp(-extract<1>(extinction) * distance),
                       exp(-extract<2>(extinction) * distance));
}
inline Float3 safe_divide(V3 numerator, V3 denominator) {
    auto component = [&](F n, F d) { Float v = 0.f; if_(d > 0.f, [&] { v = n / d; }); return v; };
    return make_float3(component(extract<0>(numerator), extract<0>(denominator)),
        component(extract<1>(numerator), extract<1>(denominator)), component(extract<2>(numerator), extract<2>(denominator)));
}
// Propagation directions: positive g scatters forward. Stable inverse CDF at g=0.
inline Float phase(V3 incoming, V3 outgoing, F g) {
    const auto c = clamp(dot3(incoming, outgoing), -1.f, 1.f);
    // This form avoids cancellation in 1 + g*g - 2*g*c near the forward peak.
    Float d = (1.f - g) * (1.f - g) + 2.f * g * (1.f - c);
    if_(g < 0.f, [&] { d = (1.f + g) * (1.f + g) - 2.f * g * (1.f + c); });
    return (1.f - g) * (1.f + g) / (4.f * pi * d * sqrt(d));
}
inline Float3 sample_phase(V3 w, F g, F u, F v) {
    const auto t = 2.f * u - 1.f, d = 1.f + g * t;
    const auto c = clamp((t * (1.f + g*g) + .5f * g * (3.f + t*t + g*g * (t*t - 1.f))) / (d*d), -1.f, 1.f);
    const auto s = sqrt(maximum(1.f - c*c, 0.f)), phi = 2.f * pi * v;
    return normalized(Frame{w}.world(make_float3(s * cos(phi), s * sin(phi), c)));
}
struct Coefficients {
    Float3 extinction = runes::float3{}, scattering = runes::float3{};
};
struct Interval {
    Float end;
    Float majorant = 0.f;
    Float3 homogeneous_extinction = runes::float3{}, homogeneous_scattering = runes::float3{};
    Bool heterogeneous = false;
};
struct RegionRay {
    const GpuVolume *region;
    Float3 origin, direction;
    Float enter = 0.f, exit;
    Bool intersects = true;
    std::unique_ptr<NanoAccessor> reader;
    RegionRay(const GpuVolume &v, V3 o, V3 d, F limit) : region(&v), origin(transformed(v.world_to_local,o,true)),
        direction(transformed(v.world_to_local,d,false)), exit(limit) {
        const float lo[]{v.bounds.min.x,v.bounds.min.y,v.bounds.min.z}, hi[]{v.bounds.max.x,v.bounds.max.y,v.bounds.max.z};
        auto axis = [&](F p, F w, unsigned a) {
            if_else(w == 0.f, [&] { if_((p < lo[a]) | (p > hi[a]), [&] { intersects = false; }); }, [&] {
                const auto a0 = (lo[a] - p) / w, a1 = (hi[a] - p) / w;
                enter = maximum(enter, minimum(a0,a1)); exit = minimum(exit, maximum(a0,a1));
            });
        };
        axis(extract<0>(origin),extract<0>(direction),0);
        axis(extract<1>(origin),extract<1>(direction),1);
        axis(extract<2>(origin),extract<2>(direction),2);
        intersects = intersects & (exit > enter);
        if (v.grid) reader = std::make_unique<NanoAccessor>(v.density, v.root_byte);
    }
    Bool active(F t) const { return intersects & (t >= enter) & (t < exit); }
    Float density(F t) {
        Float result = 0.f;
        if_(active(t), [&] {
            if (region->grid) result = reader->trilinear(origin + scale(direction,t)) * region->density_scale;
            else result = 1.f;
        });
        return result;
    }
    void interval(F t, Interval &segment) {
        const auto &v = *region;
        if_(intersects & (enter > t), [&] { segment.end = minimum(segment.end,enter); });
        if_(active(t), [&] {
            segment.end = minimum(segment.end,exit);
            if (!v.grid) {
                segment.homogeneous_extinction = segment.homogeneous_extinction + Float3{to_runes(v.sigma_a + v.sigma_s)};
                segment.homogeneous_scattering = segment.homogeneous_scattering + Float3{to_runes(v.sigma_s)};
            } else {
                segment.heterogeneous = true;
                UInt index = 0u;
                Float3 lo = to_runes(v.bounds.min), hi = to_runes(v.bounds.max);
                const auto p = origin + scale(direction,t);
                // Lookup the cell immediately in front of the ray at a split plane.
                auto forward = [](F p, F d) {
                    Float q = p;
                    if_(d > 0.f, [&] { q = next_float_up(q); });
                    if_(d < 0.f, [&] { q = next_float_down(q); }); return q;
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
                    if_(d > 0.f, [&] { segment.end = minimum(segment.end, maximum(next_float_up(t),(b-o)/d)); });
                    if_(d < 0.f, [&] { segment.end = minimum(segment.end, maximum(next_float_up(t),(a-o)/d)); });
                };
                end_axis(extract<0>(origin),extract<0>(direction),extract<0>(lo),extract<0>(hi));
                end_axis(extract<1>(origin),extract<1>(direction),extract<1>(lo),extract<1>(hi));
                end_axis(extract<2>(origin),extract<2>(direction),extract<2>(lo),extract<2>(hi));
                const auto st = v.sigma_a + v.sigma_s;
                const float extinction = std::max({st.x,st.y,st.z});
                const auto bound = bitcast<float>(extract<0>(node)) * v.density_scale * extinction;
                if_(bound > 0.f, [&] { segment.majorant = next_float_up(segment.majorant + bound); });
            }
        });
    }
};
class Walker {
    std::vector<std::unique_ptr<RegionRay>> rays;
public:
    Walker(const GpuVolumes &volumes, V3 o, V3 d, F limit) {
        for (const auto &v : volumes.regions) rays.push_back(std::make_unique<RegionRay>(v,o,d,limit));
    }
    Interval interval(F t, F limit) {
        Interval result{Float{limit}};
        for (auto &r : rays) r->interval(t,result);
        const auto h = maximum_component(result.homogeneous_extinction);
        if_((result.majorant > 0.f) | (h > 0.f), [&] { result.majorant = next_float_up(result.majorant + h); });
        return result;
    }
    Coefficients coefficients(F t) {
        Coefficients result;
        for (auto &r : rays) {
            const auto d = r->density(t);
            result.extinction = result.extinction + scale(Float3{to_runes(r->region->sigma_a + r->region->sigma_s)},d);
            result.scattering = result.scattering + scale(Float3{to_runes(r->region->sigma_s)},d);
        }
        return result;
    }
};
inline void check_majorant(const Coefficients &c, F m, UInt &invalid) {
    // A violated bound is a failed render, never a clamped or biased estimator.
    if_(!finite3(c.extinction) | !finite3(c.scattering) | (maximum_component(c.extinction) > m), [&] { invalid = 2u; });
}
struct Collision { Bool scattered = false; Float distance = 0.f; };
inline Collision sample(const GpuVolumes &volumes, V3 origin, V3 direction, F limit,
                        Float3 &beta, UInt seed, UInt &invalid) {
    Walker walker(volumes,origin,direction,limit);
    Collision result;
    UInt state = seed; Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & !result.scattered & (maximum_component(beta) > 0.f); }, [&] {
        const auto segment = walker.interval(t,limit);
        if_(!(segment.end > t), [&] { invalid = 2u; break_(); });
        if_(!segment.heterogeneous & (maximum_component(segment.homogeneous_scattering) == 0.f), [&] {
            beta = beta * exponential(segment.homogeneous_extinction,segment.end-t);
            t = segment.end; continue_();
        });
        if_(segment.majorant == 0.f, [&] { t = segment.end; continue_(); });
        while_([&] { return (t < segment.end) & !result.scattered & (invalid == 0u); }, [&] {
            const auto step = -log2(maximum(1.f-random(state),0x1p-24f)) * .6931471805599453f / segment.majorant;
            const auto candidate = maximum(next_float_up(t),t+step);
            if_(candidate >= segment.end, [&] { t = segment.end; break_(); });
            t = candidate;
            const auto c = walker.coefficients(t);
            check_majorant(c,segment.majorant,invalid);
            if_(invalid != 0u, [&] { break_(); });
            const auto null = splat(segment.majorant) - c.extinction;
            const auto s = maximum_component(beta*c.scattering), n = maximum_component(beta*null);
            if_(s+n <= 0.f, [&] { beta = runes::float3{}; break_(); });
            const auto p = s/(s+n);
            if_else(random(state) < p, [&] {
                beta = scale(beta*c.scattering,1.f/(segment.majorant*p));
                result.scattered = true; result.distance = t;
            }, [&] { beta = scale(beta*null,1.f/(segment.majorant*(1.f-p))); });
            if_(!finite3(beta), [&] { invalid = 2u; });
        });
    });
    return result;
}
inline Float3 transmittance(const GpuVolumes &volumes, V3 origin, V3 direction, F limit, UInt seed, UInt &invalid) {
    Walker walker(volumes,origin,direction,limit);
    Float3 tr = runes::float3{1,1,1};
    UInt state = seed; Float t = 0.f;
    while_([&] { return (t < limit) & (invalid == 0u) & (maximum_component(tr) > 0.f); }, [&] {
        const auto segment = walker.interval(t,limit);
        if_(!(segment.end > t), [&] { invalid = 2u; break_(); });
        if_(!segment.heterogeneous, [&] {
            tr = tr * exponential(segment.homogeneous_extinction,segment.end-t);
            t = segment.end; continue_();
        });
        if_(segment.majorant == 0.f, [&] { t = segment.end; continue_(); });
        while_([&] { return (t < segment.end) & (invalid == 0u); }, [&] {
            const auto step = -log2(maximum(1.f-random(state),0x1p-24f)) * .6931471805599453f / segment.majorant;
            const auto candidate = maximum(next_float_up(t),t+step);
            if_(candidate >= segment.end, [&] { t = segment.end; break_(); });
            t = candidate;
            const auto c = walker.coefficients(t);
            check_majorant(c,segment.majorant,invalid);
            if_(invalid != 0u, [&] { break_(); });
            tr = tr * (splat(Float{1.f}) - scale(c.extinction,1.f/segment.majorant));
        });
    });
    return tr;
}
// Cache scattering coefficients once per real event, and evaluate the full RGB
// phase mixture and the full scalar proposal PDF for every sampled direction.
class PhaseMixture {
    std::vector<Float3> scattering;
    std::vector<float> anisotropy;
    Float3 total = runes::float3{};
    Float proposal_total = 0.f;
public:
    PhaseMixture(const GpuVolumes &volumes, V3 position) {
        for (const auto &v : volumes.regions) {
            const auto p = transformed(v.world_to_local,position,true);
            const auto &b = v.bounds;
            const auto inside = (extract<0>(p) >= b.min.x) & (extract<0>(p) <= b.max.x) &
                (extract<1>(p) >= b.min.y) & (extract<1>(p) <= b.max.y) & (extract<2>(p) >= b.min.z) & (extract<2>(p) <= b.max.z);
            Float density = 0.f;
            if_(inside, [&] {
                if (v.grid) { NanoAccessor reader(v.density,v.root_byte); density = reader.trilinear(p)*v.density_scale; }
                else density = 1.f;
            });
            scattering.push_back(scale(Float3{to_runes(v.sigma_s)},density)); anisotropy.push_back(v.g);
            total = total + scattering.back(); proposal_total += maximum_component(scattering.back());
        }
    }
    struct Evaluation { Float3 value; Pdf pdf; };
    Evaluation evaluate(V3 w, V3 wi) const {
        Float3 sum = runes::float3{}; Float pdf = 0.f;
        for (unsigned i = 0; i < scattering.size(); ++i) {
            const auto p = phase(w,wi,Float{anisotropy[i]});
            sum = sum + scale(scattering[i],p); pdf += maximum_component(scattering[i])*p;
        }
        Float density = 0.f;
        if_(proposal_total > 0.f, [&] { density = pdf/proposal_total; });
        return {safe_divide(sum,total),solid_angle_pdf(density)};
    }
    Float3 sample(V3 w, F component, F u, F v) const {
        Float selection = component * proposal_total, g = 0.f;
        Bool chosen = false;
        for (unsigned i = 0; i < scattering.size(); ++i) {
            const auto weight = maximum_component(scattering[i]);
            if_(!chosen & (weight > 0.f), [&] {
                // Retain the last nonzero component if rounding reaches the upper endpoint.
                g = anisotropy[i];
                if_(selection < weight, [&] { chosen = true; }); selection -= weight;
            });
        }
        return sample_phase(w,g,u,v);
    }
};
} // namespace sowilo::gpu::volume
