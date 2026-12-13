#pragma once
#include "core/shader.hpp"
#include "light/emitter_record.hpp"
#include "scene/volume_tables.hpp"
#include "scene/aggregate.hpp"
#include "light/emitter_query_types.hpp"
#include "core/numerical_diagnostics.hpp"

namespace sowilo::dsl::volume {
struct TableEmitter {
    const VolumeTables &tables;
    Value<VolumeEmitter> record;
    TableEmitter(const VolumeTables &t, UInt id) : tables(t), record(t.emitters->read(id)) {}
    auto node(UInt index) const { return tables.emitter_nodes->read(record.nodes + index); }
    Float3 to_unit(Float3 p, bool point = true) const { return table_transform(record.world_to_unit, p, point); }
    Float3 to_world(Float3 p) const { return table_transform(record.unit_to_world, p); }
};

// The emitter aggregate contains finite proposal boxes with emitter IDs in
// additive root zero. Physical boundary activation never restricts q_V: its
// marginal includes every proposed emitter, including unbounded boundary media
// carrying finite proposal boxes and independent source-only regions.
inline Pdf runtime_emission_direction_pdf(const VolumeTables &tables, const VolumeAggregateResources &emitter_aggregate,
                                          Float3 reference, Float3 wi, Var<std::uint32_t> &invalid) {
    Var pdf = 0.f;
    const auto emitters = UInt{static_cast<unsigned>(tables.emitters.size())};
    SOWILO_NUMERICAL_FAILURE_IF(
        invalid, NumericalFailure::VolumeProposal,
        all(emitters > 0u, any(!finite3(reference), !finite3(wi), !(emission_max_abs(wi) > 0.f))));
    $if (invalid == 0u) {
        visit_aggregate_ray(emitter_aggregate, reference, wi, Float{ray_max}, UInt{0u}, [&](UInt id, Float, Float) {
            const TableEmitter emitter(tables, id);
            const auto origin = emitter.to_unit(reference), local_direction = emitter.to_unit(wi, false);
            const auto rate = emission_max_abs(local_direction);
            $if (numerical_checks ? all(rate > 0.f, isfinite(rate), finite3(origin)) : Bool{true}) {
                const auto direction = local_direction * (1.f / rate);
                Var enter = 0.f, exit = ray_max;
                Var intersects = true;
                auto axis = [&](Float p, Float d) {
                    $if (d == 0.f) {
                        $if (any(p < 0.f, p > 1.f)) {
                            intersects = false;
                        };
                    } $else {
                        const auto a = -p / d, b = (1.f - p) / d;
                        enter = maximum(enter, minimum(a, b));
                        exit = minimum(exit, maximum(a, b));
                    };
                };
                axis(origin.x, direction.x);
                axis(origin.y, direction.y);
                axis(origin.z, direction.z);
                $if (all(intersects, exit > enter)) {
                    // Combine scales before cubing, preserving tiny/large emitter
                    // angular Jacobians without forming an FP32 world volume.
                    const auto scaled_rate = rate * emitter.record.volume_scale;
                    const auto jacobian = scaled_rate * scaled_rate * scaled_rate;
                    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal,
                                                any(!(jacobian > 0.f), !isfinite(jacobian)));
                    Var t = def(enter);
                    $while (all(t < exit, invalid == 0u)) {
                        const auto point = origin + direction * t;
                        Var index = 0u;
                        Var lower = runes::float3{}, upper = runes::float3{1, 1, 1};
                        Var node = emitter.node(index);
                        $while (node.children != 0u) {
                            const auto middle = (lower + upper) * .5f;
                            Var child = 0u;
                            auto high = [&](Float p, Float m, Float d) { return any(p > m, all(p == m, d >= 0.f)); };
                            $if (high(point.x, middle.x, direction.x)) {
                                child += 4u;
                            };
                            $if (high(point.y, middle.y, direction.y)) {
                                child += 2u;
                            };
                            $if (high(point.z, middle.z, direction.z)) {
                                child += 1u;
                            };
                            emitter_child_bounds(child, lower, upper);
                            index = node.children + child;
                            node = emitter.node(index);
                        };
                        Var end = def(exit);
                        auto end_axis = [&](Float p, Float d, Float lo, Float hi) {
                            $if (d > 0.f) {
                                end = minimum(end, (hi - p) / d);
                            };
                            $if (d < 0.f) {
                                end = minimum(end, (lo - p) / d);
                            };
                        };
                        end_axis(origin.x, direction.x, lower.x, upper.x);
                        end_axis(origin.y, direction.y, lower.y, upper.y);
                        end_axis(origin.z, direction.z, lower.z, upper.z);
                        $if (end > t) {
                            pdf += node.unit_pdf * ((end - t) / jacobian) * (t * t + t * end + end * end) / 3.f;
                        };
                        t = maximum(end, maximum(next_float_up(t), 0x1p-126f));
                    };
                };
            } $else {
                if constexpr (numerical_checks)
                    invalid |= volume_failure_flag | failure_bit(NumericalFailure::VolumeProposal);
            };
        });
    };
    SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal, !isfinite(pdf));
    return solid_angle_pdf(pdf);
}

inline EmissionDirectionSample runtime_sample_emission_direction(const VolumeTables &tables,
                                                                 const VolumeAggregateResources &emitter_aggregate,
                                                                 Float3 reference, Var<std::uint32_t> &state,
                                                                 Var<std::uint32_t> &invalid) {
    EmissionDirectionSample result;
    // The random-stream contract remains four draws, including empty proposals.
    const auto choice = random(state), x = random(state), y = random(state), z = random(state);
    const UInt emitter_count{static_cast<unsigned>(tables.emitters.size())};
    Var lower = 0u, upper = emitter_count;
    // Global emitter CDF intervals are ordered and contiguous after packing.
    $while (lower < upper) {
        const auto middle = lower + (upper - lower) / 2u;
        const TableEmitter emitter(tables, middle);
        $if (choice >= emitter.record.cdf_upper) {
            lower = middle + 1u;
        } $else {
            upper = middle;
        };
    };
    $if (lower < emitter_count) {
        const TableEmitter emitter(tables, lower);
        const auto properties = emitter.record;
        $if (all(choice >= properties.cdf_lower, choice < properties.cdf_upper)) {
            Var node = emitter.node(UInt{0u});
            Var lo = runes::float3{}, hi = runes::float3{1, 1, 1};
            $while (node.children != 0u) {
                const UInt first{node.children};
                Var child = 0u;
                $while (all(child < 7u, choice >= emitter.node(first + child).cdf_upper)) {
                    child += 1u;
                };
                emitter_child_bounds(child, lo, hi);
                node = emitter.node(first + child);
            };
            const auto point = lo + (hi - lo) * make_float3(x, y, z);
            const auto delta = emitter.to_world(point) - reference;
            const auto magnitude = emission_max_abs(delta);
            SOWILO_NUMERICAL_FAILURE_IF(invalid, NumericalFailure::VolumeProposal, !finite3(delta));
            $if (magnitude > 0.f) {
                result.wi = normalized(delta * (1.f / magnitude));
                result.valid = true;
            };
        };
    };
    $if (result.valid) {
        result.pdf = runtime_emission_direction_pdf(tables, emitter_aggregate, reference, result.wi, invalid);
        result.valid = all(result.pdf.value > 0.f, invalid == 0u);
    };
    return result;
}
} // namespace sowilo::dsl::volume
