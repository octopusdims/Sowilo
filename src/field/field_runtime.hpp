#pragma once
#include "field/field_record.hpp"
#include "field/table_view.hpp"
#include "field/arena_nano_reader.hpp"
#include "field/field.hpp"

namespace sowilo::dsl::volume {
inline Bool table_contains(V3 lower, V3 upper, V3 point) {
    return (point.x >= lower.x) & (point.x <= upper.x) &
           (point.y >= lower.y) & (point.y <= upper.y) &
           (point.z >= lower.z) & (point.z <= upper.z);
}
inline constexpr float nano_coordinate_limit = 2147483648.f;
inline Bool runtime_nano_index_safe(V3 p) {
    return finite3(p) & (p.x >= -nano_coordinate_limit) & (p.y >= -nano_coordinate_limit) &
           (p.z >= -nano_coordinate_limit) & (p.x < nano_coordinate_limit) &
           (p.y < nano_coordinate_limit) & (p.z < nano_coordinate_limit);
}
inline Float3 table_clamp(V3 value, V3 lower, V3 upper) { return clamp(value, lower, upper); }
// The recorded program is shared by every field. Immutable typed records let
// the compiler remove unreachable opcode paths without scene-specific summaries.
// All input slots precede consumers; loops and resource count stay bounded.
inline Float3 runtime_field_value(const FieldTableView &tables, U field_id, V3 query_point) {
    const auto field = table_field(tables, field_id);
    const auto begin = field.begin, count = field.count;
    Var<runes::float3> result = field.lower;
    if_((field.flags & volume_table::Constant) == 0u, [&] {
        PrivateArray<runes::float3> values(runtime_storage_capacity(tables.recording.max_field_nodes),
                                           "field_vm_values");
        for_(count, [&](UInt i) {
            const auto node = tables.programs.instructions->read(begin + i);
            const auto op = node.operation;
            const auto lower = node.lower, upper = node.upper, parameters = node.parameters;
            Var<runes::float3> value = parameters;
            auto grid = [&] {
                const auto asset = table_asset(tables, node.asset);
                value = splat(asset.background);
                const auto p = table_transform(node.to_index, query_point);
                const auto safe = runtime_nano_index_safe(p);
                if_(safe, [&] {
                    ArenaNanoAccessor reader(tables.programs.words, asset.base_byte, asset.root_byte);
                    value.store(splat(reader.trilinear(p)));
                });
            };
            auto remap = [&] {
                value.store(
                    splat(values.read(node.first).x * parameters.x + parameters.y));
            };
            auto ramp = [&] {
                const auto input = values.read(node.first).x;
                const auto points = node.ramp_begin, points_count = node.ramp_count;
                const auto first = tables.programs.ramps->read(points);
                value.store(first.value);
                for_(points_count - 1u, [&](UInt point) {
                    const auto left = tables.programs.ramps->read(points + point),
                               right = tables.programs.ramps->read(points + point + 1u);
                    const auto lo = left.position, hi = right.position;
                    const auto a_rgb = left.value;
                    const auto b_rgb = right.value;
                    if_((input > lo) & (input < hi), [&] {
                        // Half coordinates for crossing spans prevent hi-lo
                        // overflow, just as the legacy host-prepared evaluator.
                        Var<float> width = hi - lo, numerator = input - lo;
                        if_(!isfinite(width.load()), [&] {
                            width.store(hi * .5f - lo * .5f);
                            numerator.store(input * .5f - lo * .5f);
                        });
                        const auto t = clamp(numerator.load() / width.load(), 0.f, 1.f);
                        value.store(scale(a_rgb, 1.f - t) + scale(b_rgb, t));
                    });
                    if_(input >= hi, [&] { value.store(b_rgb); });
                });
            };
            auto rgb = [&] {
                value.store(make_float3(values.read(node.first).x, values.read(node.second).x,
                                        values.read(node.third).x));
            };
            dispatch(
                op, [] {}, dispatch_case(unsigned(VolumeFieldOp::Grid), grid),
                dispatch_case(unsigned(VolumeFieldOp::Remap), remap),
                dispatch_case(unsigned(VolumeFieldOp::ScalarRamp), ramp),
                dispatch_case(unsigned(VolumeFieldOp::ColorRamp), ramp),
                dispatch_case(unsigned(VolumeFieldOp::Rgb), rgb));
            result.store(table_clamp(value.load(), lower, upper));
            values.write(i, result.load());
        });
    });
    return result.load();
}
inline Float3 runtime_field_upper(const FieldTableView &tables, U field_id) {
    return table_field(tables, field_id).upper;
}
} // namespace sowilo::dsl::volume
