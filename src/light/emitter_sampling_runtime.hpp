#pragma once
#include "light/emitter_record.hpp"
#include "scene/volume_tables.hpp"
#include "scene/aggregate.hpp"
#include "light/emitter_query_types.hpp"
#include "core/numerical_diagnostics.hpp"

namespace sowilo::dsl::volume {
struct TableEmitter {
    const VolumeTables &tables;
    Value<VolumeEmitter> record;
    TableEmitter(const VolumeTables &t, U id) : tables(t), record(t.emitters->read(id)) {}
    auto node(U index) const { return tables.emitter_nodes->read(record.nodes + index); }
    Float3 to_unit(V3 p, bool point = true) const { return table_transform(record.world_to_unit, p, point); }
    Float3 to_world(V3 p) const { return table_transform(record.unit_to_world, p); }
};

// The emitter aggregate contains finite proposal boxes with emitter IDs in
// additive root zero. Physical boundary activation never restricts q_V: its
// marginal includes every proposed emitter, including unbounded boundary media
// carrying finite proposal boxes and independent source-only regions.
inline Pdf runtime_emission_direction_pdf(const VolumeTables &tables, const VolumeAggregateResources &emitter_aggregate,
                                          V3 reference, V3 wi, Var<std::uint32_t> &invalid) {
    Var<float> pdf = 0.f;
    const auto emitters = UInt{static_cast<unsigned>(tables.emitters.size())};
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                (emitters > 0u) & (!finite3(reference) | !finite3(wi) | !(emission_max_abs(wi) > 0.f)));
    if_(invalid.load() == 0u, [&] {
        visit_aggregate_ray(emitter_aggregate, reference, wi, Float{ray_max}, UInt{0u}, [&](UInt id, F, F) {
            const TableEmitter emitter(tables, id);
            const auto origin = emitter.to_unit(reference), local_direction = emitter.to_unit(wi, false);
            const auto rate = emission_max_abs(local_direction);
            if_else(
                numerical_checks ? (rate > 0.f) & isfinite(rate) & finite3(origin) : Bool{true},
                [&] {
                    const auto direction = scale(local_direction, 1.f / rate);
                    Var<float> enter = 0.f, exit = ray_max;
                    Var<bool> intersects = true;
                    auto axis = [&](F p, F d) {
                        if_else(
                            d == 0.f, [&] { if_((p < 0.f) | (p > 1.f), [&] { intersects.store(false); }); },
                            [&] {
                                const auto a = -p / d, b = (1.f - p) / d;
                                enter.store(maximum(enter.load(), minimum(a, b)));
                                exit.store(minimum(exit.load(), maximum(a, b)));
                            });
                    };
                    axis(extract<0>(origin), extract<0>(direction));
                    axis(extract<1>(origin), extract<1>(direction));
                    axis(extract<2>(origin), extract<2>(direction));
                    if_(intersects.load() & (exit.load() > enter.load()), [&] {
                        // Combine scales before cubing, preserving tiny/large emitter
                        // angular Jacobians without forming an FP32 world volume.
                        const auto scaled_rate = rate * emitter.record.volume_scale;
                        const auto jacobian = scaled_rate * scaled_rate * scaled_rate;
                        SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                                    !(jacobian > 0.f) | !isfinite(jacobian));
                        Var<float> t = enter.load();
                        while_(
                            [&] { return (t.load() < exit.load()) & (invalid.load() == 0u); },
                            [&] {
                                const auto point = origin + scale(direction, t.load());
                                Var<std::uint32_t> index = 0u;
                                Var<runes::float3> lower = runes::float3{}, upper = runes::float3{1, 1, 1};
                                Var<EmissionNode> node = emitter.node(index.load());
                                while_([&] { return node.children != 0u; },
                                       [&] {
                                           const auto middle = scale(lower.load() + upper.load(), .5f);
                                           Var<std::uint32_t> child = 0u;
                                           auto high = [&](F p, F m, F d) { return (p > m) | ((p == m) & (d >= 0.f)); };
                                           if_(high(extract<0>(point), extract<0>(middle), extract<0>(direction)),
                                               [&] { child.store(child.load() + (4u)); });
                                           if_(high(extract<1>(point), extract<1>(middle), extract<1>(direction)),
                                               [&] { child.store(child.load() + (2u)); });
                                           if_(high(extract<2>(point), extract<2>(middle), extract<2>(direction)),
                                               [&] { child.store(child.load() + (1u)); });
                                           emitter_child_bounds(child.load(), lower, upper);
                                           index.store(node.children + child.load());
                                           node.store(emitter.node(index.load()));
                                       });
                                Var<float> end = exit.load();
                                auto end_axis = [&](F p, F d, F lo, F hi) {
                                    if_(d > 0.f, [&] { end.store(minimum(end.load(), (hi - p) / d)); });
                                    if_(d < 0.f, [&] { end.store(minimum(end.load(), (lo - p) / d)); });
                                };
                                end_axis(extract<0>(origin), extract<0>(direction), extract<0>(lower.load()),
                                         extract<0>(upper.load()));
                                end_axis(extract<1>(origin), extract<1>(direction), extract<1>(lower.load()),
                                         extract<1>(upper.load()));
                                end_axis(extract<2>(origin), extract<2>(direction), extract<2>(lower.load()),
                                         extract<2>(upper.load()));
                                if_(end.load() > t.load(), [&] {
                                    pdf.store(pdf.load() +
                                              (node.unit_pdf * ((end.load() - t.load()) / jacobian) *
                                               (t.load() * t.load() + t.load() * end.load() + end.load() * end.load()) /
                                               3.f));
                                });
                                t.store(maximum(end.load(), maximum(next_float_up(t.load()), 0x1p-126f)));
                            });
                    });
                },
                [&] {
                    if constexpr (numerical_checks)
                        invalid.store(invalid.load() | volume_failure_flag |
                                      failure_bit(NumericalFailure::VolumeProposal));
                });
        });
    });
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal, !isfinite(pdf.load()));
    return solid_angle_pdf(pdf.load());
}

inline EmissionDirectionSample runtime_sample_emission_direction(const VolumeTables &tables,
                                                                 const VolumeAggregateResources &emitter_aggregate,
                                                                 V3 reference, Var<std::uint32_t> &state,
                                                                 Var<std::uint32_t> &invalid) {
    EmissionDirectionSample result;
    // The random-stream contract remains four draws, including empty proposals.
    const auto choice = random(state), x = random(state), y = random(state), z = random(state);
    const UInt emitter_count{static_cast<unsigned>(tables.emitters.size())};
    Var<std::uint32_t> lower = 0u, upper = emitter_count;
    // Global emitter CDF intervals are ordered and contiguous after packing.
    while_([&] { return lower.load() < upper.load(); },
           [&] {
               const auto middle = lower.load() + (upper.load() - lower.load()) / 2u;
               const TableEmitter emitter(tables, middle);
               if_else(
                   choice >= emitter.record.cdf_upper, [&] { lower.store(middle + 1u); }, [&] { upper.store(middle); });
           });
    if_(lower.load() < emitter_count, [&] {
        const TableEmitter emitter(tables, lower.load());
        const auto properties = emitter.record;
        if_((choice >= properties.cdf_lower) & (choice < properties.cdf_upper), [&] {
            Var<EmissionNode> node = emitter.node(UInt{0u});
            Var<runes::float3> lo = runes::float3{}, hi = runes::float3{1, 1, 1};
            while_(
                [&] { return node.children != 0u; },
                [&] {
                    const UInt first{node.children};
                    Var<std::uint32_t> child = 0u;
                    while_(
                        [&] { return (child.load() < 7u) & (choice >= emitter.node(first + child.load()).cdf_upper); },
                        [&] { child.store(child.load() + (1u)); });
                    emitter_child_bounds(child.load(), lo, hi);
                    node.store(emitter.node(first + child.load()));
                });
            const auto point = lo.load() + (hi.load() - lo.load()) * make_float3(x, y, z);
            const auto delta = emitter.to_world(point) - reference;
            const auto magnitude = emission_max_abs(delta);
            SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal, !finite3(delta));
            if_(magnitude > 0.f, [&] {
                result.wi.store(normalized(scale(delta, 1.f / magnitude)));
                result.valid.store(true);
            });
        });
    });
    if_(result.valid.load(), [&] {
        result.pdf.store(
            runtime_emission_direction_pdf(tables, emitter_aggregate, reference, result.wi.load(), invalid));
        result.valid.store((result.pdf.value.load() > 0.f) & (invalid.load() == 0u));
    });
    return result;
}
} // namespace sowilo::dsl::volume
