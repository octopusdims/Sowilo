#pragma once
#include "volume/density_sampling.hpp"
#include "volume/tracking_common.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu::volume {
inline Float emission_max_abs(V3 v) {
    return maximum(absolute(extract<0>(v)), maximum(absolute(extract<1>(v)), absolute(extract<2>(v))));
}
inline void emitter_child_bounds(UInt child, Float3 &lo, Float3 &hi) {
    const auto mid = scale(lo + hi, .5f);
    Float lx = extract<0>(lo), ly = extract<1>(lo), lz = extract<2>(lo);
    Float hx = extract<0>(hi), hy = extract<1>(hi), hz = extract<2>(hi);
    if_else((child & 4u) != 0u, [&] { lx = extract<0>(mid); }, [&] { hx = extract<0>(mid); });
    if_else((child & 2u) != 0u, [&] { ly = extract<1>(mid); }, [&] { hy = extract<1>(mid); });
    if_else((child & 1u) != 0u, [&] { lz = extract<2>(mid); }, [&] { hz = extract<2>(mid); });
    lo = make_float3(lx, ly, lz);
    hi = make_float3(hx, hy, hz);
}

// Marginalize the sampled source position along the entire ray:
// q_omega(w) = integral q_V(x+t*w) t^2 dt.
// Every overlapping cell/emitter contributes. Neither a sampled endpoint PDF
// nor q_V*r^2 at one point is a solid-angle PDF suitable for angular MIS.
inline Pdf emission_direction_pdf(const GpuVolumes &volumes, V3 reference, V3 wi, UInt &invalid) {
    Float pdf = 0.f;
    for (const auto &emitter : volumes.emitters) {
        const auto origin = transformed(emitter.world_to_unit, reference, true);
        const auto local_direction = transformed(emitter.world_to_unit, wi, false);
        const auto rate = emission_max_abs(local_direction);
        if_else(
            (rate > 0.f) & isfinite(rate) & finite3(origin),
            [&] {
                const auto d = scale(local_direction, 1.f / rate);
                Float enter = 0.f, exit = ray_max;
                Bool intersects = true;
                auto axis = [&](F p, F w) {
                    if_else(
                        w == 0.f, [&] { if_((p < 0.f) | (p > 1.f), [&] { intersects = false; }); },
                        [&] {
                            const auto a = -p / w, b = (1.f - p) / w;
                            enter = maximum(enter, minimum(a, b));
                            exit = minimum(exit, maximum(a, b));
                        });
                };
                axis(extract<0>(origin), extract<0>(d));
                axis(extract<1>(origin), extract<1>(d));
                axis(extract<2>(origin), extract<2>(d));
                if_(intersects & (exit > enter), [&] {
                    // Combine length scales before cubing: world volume itself may
                    // overflow/underflow FP32 even when the angular Jacobian fits.
                    const auto scaled_rate = rate * emitter.volume_scale;
                    const auto jacobian = scaled_rate * scaled_rate * scaled_rate;
                    if_(!(jacobian > 0.f) | !isfinite(jacobian),
                        [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
                    Float t = enter;
                    while_(
                        [&] { return (t < exit) & (invalid == 0u); },
                        [&] {
                            const auto p = origin + scale(d, t);
                            UInt index = 0u;
                            Float3 lo = runes::float3{}, hi = runes::float3{1, 1, 1};
                            auto node = emitter.nodes->read(index);
                            while_([&] { return bitcast<unsigned>(extract<3>(node)) != 0u; },
                                   [&] {
                                       const auto mid = scale(lo + hi, .5f);
                                       UInt child = 0u;
                                       auto high = [&](F p, F m, F w) { return (p > m) | ((p == m) & (w >= 0.f)); };
                                       if_(high(extract<0>(p), extract<0>(mid), extract<0>(d)), [&] { child += 4u; });
                                       if_(high(extract<1>(p), extract<1>(mid), extract<1>(d)), [&] { child += 2u; });
                                       if_(high(extract<2>(p), extract<2>(mid), extract<2>(d)), [&] { child += 1u; });
                                       emitter_child_bounds(child, lo, hi);
                                       index = bitcast<unsigned>(extract<3>(node)) + child;
                                       node = emitter.nodes->read(index);
                                   });
                            Float end = exit;
                            auto end_axis = [&](F p, F w, F a, F b) {
                                if_(w > 0.f, [&] { end = minimum(end, (b - p) / w); });
                                if_(w < 0.f, [&] { end = minimum(end, (a - p) / w); });
                            };
                            end_axis(extract<0>(origin), extract<0>(d), extract<0>(lo), extract<0>(hi));
                            end_axis(extract<1>(origin), extract<1>(d), extract<1>(lo), extract<1>(hi));
                            end_axis(extract<2>(origin), extract<2>(d), extract<2>(lo), extract<2>(hi));
                            if_(end > t, [&] {
                                pdf += extract<2>(node) * ((end - t) / jacobian) * (t * t + t * end + end * end) / 3.f;
                            });
                            // Recompute the leaf on the forward side even if FP32
                            // cancellation places the point just behind a split plane.
                            t = maximum(end, maximum(next_float_up(t), 0x1p-126f));
                        });
                });
            },
            [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    }
    if_(!isfinite(pdf), [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    return solid_angle_pdf(pdf);
}

struct EmissionDirectionSample {
    Bool valid = false;
    Float3 wi = runes::float3{};
    Pdf pdf = solid_angle_pdf(Float{0.f});
};
inline EmissionDirectionSample sample_emission_direction(const GpuVolumes &volumes, V3 reference, UInt &state,
                                                         UInt &invalid) {
    EmissionDirectionSample result;
    const auto choice = random(state), x = random(state), y = random(state), z = random(state);
    for (const auto &emitter : volumes.emitters) {
        if_((choice >= emitter.cdf_begin) & (choice < emitter.cdf_end), [&] {
            auto node = emitter.nodes->read(0u);
            Float3 lo = runes::float3{}, hi = runes::float3{1, 1, 1};
            while_([&] { return bitcast<unsigned>(extract<3>(node)) != 0u; },
                   [&] {
                       const auto first = bitcast<unsigned>(extract<3>(node));
                       UInt child = 0u;
                       while_([&] { return (child < 7u) & (choice >= extract<1>(emitter.nodes->read(first + child))); },
                              [&] { child += 1u; });
                       emitter_child_bounds(child, lo, hi);
                       node = emitter.nodes->read(first + child);
                   });
            const auto point = lo + (hi - lo) * make_float3(x, y, z);
            const auto delta = transformed(emitter.unit_to_world, point, true) - reference;
            const auto magnitude = emission_max_abs(delta);
            if_(!finite3(delta), [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
            if_(magnitude > 0.f, [&] {
                result.wi = normalized(scale(delta, 1.f / magnitude));
                result.valid = true;
            });
        });
    }
    if_(result.valid, [&] {
        result.pdf = emission_direction_pdf(volumes, reference, result.wi, invalid);
        result.valid = result.pdf.value > 0.f;
    });
    return result;
}
} // namespace sowilo::gpu::volume
