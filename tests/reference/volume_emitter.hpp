#pragma once
#include "reference/density_sampling.hpp"
#include "light/emitter_query_types.hpp"
#include "light/emitter_sampling_runtime.hpp"
#include "scene/volumes_runtime.hpp"
#include "transport/tracking_common.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl::volume::reference {

// Marginalize the sampled source position along the entire ray:
// q_omega(w) = integral q_V(x+t*w) t^2 dt.
// Every overlapping cell/emitter contributes. Neither a sampled endpoint PDF
// nor q_V*r^2 at one point is a solid-angle PDF suitable for angular MIS.
inline Pdf emission_direction_pdf(const ReferenceVolumes &volumes, Float3 reference, Float3 wi, Var<std::uint32_t> &invalid) {
    Var<float> pdf = 0.f;
    for (const auto &emitter : volumes.emitters) {
        const auto origin = transformed(emitter.world_to_unit, reference, true);
        const auto local_direction = transformed(emitter.world_to_unit, wi, false);
        const auto rate = emission_max_abs(local_direction);
        if_else(
            (rate > 0.f) & isfinite(rate) & finite3(origin),
            [&] {
                const auto d = scale(local_direction, 1.f / rate);
                Var<float> enter = 0.f, exit = ray_max;
                Var<bool> intersects = true;
                auto axis = [&](Float p, Float w) {
                    if_else(
                        w == 0.f, [&] { if_((p < 0.f) | (p > 1.f), [&] { intersects.store(false); }); },
                        [&] {
                            const auto a = -p / w, b = (1.f - p) / w;
                            enter.store(maximum(enter.load(), minimum(a, b)));
                            exit.store(minimum(exit.load(), maximum(a, b)));
                        });
                };
                axis(extract<0>(origin), extract<0>(d));
                axis(extract<1>(origin), extract<1>(d));
                axis(extract<2>(origin), extract<2>(d));
                if_(intersects.load() & (exit.load() > enter.load()), [&] {
                    // Combine length scales before cubing: world volume itself may
                    // overflow/underflow FP32 even when the angular Jacobian fits.
                    const auto scaled_rate = rate * emitter.volume_scale;
                    const auto jacobian = scaled_rate * scaled_rate * scaled_rate;
                    if_(!(jacobian > 0.f) | !isfinite(jacobian),
                        [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
                    Var<float> t = enter.load();
                    while_(
                        [&] { return (t.load() < exit.load()) & (invalid.load() == 0u); },
                        [&] {
                            const auto p = origin + scale(d, t.load());
                            Var<std::uint32_t> index = 0u;
                            Var<runes::float3> lo = runes::float3{}, hi = runes::float3{1, 1, 1};
                            Var<runes::float4> node = emitter.nodes->read(index.load());
                            while_([&] { return bitcast<unsigned>(extract<3>(node.load())) != 0u; },
                                   [&] {
                                       const auto mid = scale(lo.load() + hi.load(), .5f);
                                       Var<std::uint32_t> child = 0u;
                                       auto high = [&](Float p, Float m, Float w) { return (p > m) | ((p == m) & (w >= 0.f)); };
                                       if_(high(extract<0>(p), extract<0>(mid), extract<0>(d)),
                                           [&] { child.store(child.load() + (4u)); });
                                       if_(high(extract<1>(p), extract<1>(mid), extract<1>(d)),
                                           [&] { child.store(child.load() + (2u)); });
                                       if_(high(extract<2>(p), extract<2>(mid), extract<2>(d)),
                                           [&] { child.store(child.load() + (1u)); });
                                       emitter_child_bounds(child.load(), lo, hi);
                                       index.store(bitcast<unsigned>(extract<3>(node.load())) + child.load());
                                       node.store(emitter.nodes->read(index.load()));
                                   });
                            Var<float> end = exit.load();
                            auto end_axis = [&](Float p, Float w, Float a, Float b) {
                                if_(w > 0.f, [&] { end.store(minimum(end.load(), (b - p) / w)); });
                                if_(w < 0.f, [&] { end.store(minimum(end.load(), (a - p) / w)); });
                            };
                            end_axis(extract<0>(origin), extract<0>(d), extract<0>(lo.load()), extract<0>(hi.load()));
                            end_axis(extract<1>(origin), extract<1>(d), extract<1>(lo.load()), extract<1>(hi.load()));
                            end_axis(extract<2>(origin), extract<2>(d), extract<2>(lo.load()), extract<2>(hi.load()));
                            if_(end.load() > t.load(), [&] {
                                pdf.store(pdf.load() +
                                          (extract<2>(node.load()) * ((end.load() - t.load()) / jacobian) *
                                           (t.load() * t.load() + t.load() * end.load() + end.load() * end.load()) /
                                           3.f));
                            });
                            // Recompute the leaf on the forward side even if FP32
                            // cancellation places the point just behind a split plane.
                            t.store(maximum(end.load(), maximum(next_float_up(t.load()), 0x1p-126f)));
                        });
                });
            },
            [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    }
    if_(!isfinite(pdf.load()), [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
    return solid_angle_pdf(pdf.load());
}

inline EmissionDirectionSample sample_emission_direction(const ReferenceVolumes &volumes, Float3 reference,
                                                         Var<std::uint32_t> &state, Var<std::uint32_t> &invalid) {
    EmissionDirectionSample result;
    const auto choice = random(state), x = random(state), y = random(state), z = random(state);
    for (const auto &emitter : volumes.emitters) {
        if_((choice >= emitter.cdf_begin) & (choice < emitter.cdf_end), [&] {
            Var<runes::float4> node = emitter.nodes->read(0u);
            Var<runes::float3> lo = runes::float3{}, hi = runes::float3{1, 1, 1};
            while_([&] { return bitcast<unsigned>(extract<3>(node.load())) != 0u; },
                   [&] {
                       const auto first = bitcast<unsigned>(extract<3>(node.load()));
                       Var<std::uint32_t> child = 0u;
                       while_(
                           [&] {
                               return (child.load() < 7u) &
                                      (choice >= extract<1>(emitter.nodes->read(first + child.load())));
                           },
                           [&] { child.store(child.load() + (1u)); });
                       emitter_child_bounds(child.load(), lo, hi);
                       node.store(emitter.nodes->read(first + child.load()));
                   });
            const auto point = lo.load() + (hi.load() - lo.load()) * make_float3(x, y, z);
            const auto delta = transformed(emitter.unit_to_world, point, true) - reference;
            const auto magnitude = emission_max_abs(delta);
            if_(!finite3(delta), [&] { tracking_failure(invalid, NumericalFailure::VolumeProposal); });
            if_(magnitude > 0.f, [&] {
                result.wi.store(normalized(scale(delta, 1.f / magnitude)));
                result.valid.store(true);
            });
        });
    }
    if_(result.valid.load(), [&] {
        result.pdf.store(emission_direction_pdf(volumes, reference, result.wi.load(), invalid));
        result.valid.store(result.pdf.value.load() > 0.f);
    });
    return result;
}
} // namespace sowilo::dsl::volume::reference
