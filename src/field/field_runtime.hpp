#pragma once
#include "core/shader.hpp"
#include "field/field_record.hpp"
#include "field/table_view.hpp"
#include "field/arena_nano_reader.hpp"
#include "field/field.hpp"

namespace sowilo::dsl::volume {
inline Bool table_contains(Float3 lower, Float3 upper, Float3 point) {
    return all(point.x >= lower.x, point.x <= upper.x, point.y >= lower.y, point.y <= upper.y, point.z >= lower.z,
               point.z <= upper.z);
}
inline constexpr float nano_coordinate_limit = 2147483648.f;
inline Bool runtime_nano_index_safe(Float3 p) {
    return all(finite3(p), p.x >= -nano_coordinate_limit, p.y >= -nano_coordinate_limit, p.z >= -nano_coordinate_limit,
               p.x < nano_coordinate_limit, p.y < nano_coordinate_limit, p.z < nano_coordinate_limit);
}
inline Float3 table_clamp(Float3 value, Float3 lower, Float3 upper) { return clamp(value, lower, upper); }
// The recorded program is shared by every field. Immutable typed records let
// the compiler remove unreachable opcode paths without scene-specific summaries.
// All input slots precede consumers; loops and resource count stay bounded.
inline Float3 runtime_field_value(const FieldTableView &tables, UInt field_id, Float3 query_point) {
    const auto field = table_field(tables, field_id);
    const auto begin = field.begin, count = field.count;
    Var result = field.lower;
    $if ((field.flags & volume_table::Constant) == 0u) {
        PrivateArray<runes::float3> values(runtime_storage_capacity(tables.recording.max_field_nodes),
                                           "field_vm_values");
        $for (i, count) {
            const auto node = tables.programs.instructions->read(begin + i);
            const auto op = node.operation;
            const auto lower = node.lower, upper = node.upper, parameters = node.parameters;
            Var value = parameters;
            auto grid = [&] {
                const auto asset = table_asset(tables, node.asset);
                value = Float3{asset.background};
                const auto p = table_transform(node.to_index, query_point);
                const auto safe = runtime_nano_index_safe(p);
                $if (safe) {
                    ArenaNanoAccessor reader(tables.programs.words, asset.base_byte, asset.root_byte);
                    value = Float3{reader.trilinear(p)};
                };
            };
            auto remap = [&] { value = Float3{values.read(node.first).x * parameters.x + parameters.y}; };
            auto ramp = [&] {
                const auto input = values.read(node.first).x;
                const auto points = node.ramp_begin, points_count = node.ramp_count;
                const auto first = tables.programs.ramps->read(points);
                value = first.value;
                $for (point, points_count - 1u) {
                    const auto left = tables.programs.ramps->read(points + point),
                               right = tables.programs.ramps->read(points + point + 1u);
                    const auto lo = left.position, hi = right.position;
                    const auto a_rgb = left.value;
                    const auto b_rgb = right.value;
                    $if (all(input > lo, input < hi)) {
                        // Half coordinates for crossing spans prevent hi-lo
                        // overflow, just as the legacy host-prepared evaluator.
                        Var width = hi - lo, numerator = input - lo;
                        $if (!isfinite(width)) {
                            width = hi * .5f - lo * .5f;
                            numerator = input * .5f - lo * .5f;
                        };
                        const auto t = clamp(numerator / width, 0.f, 1.f);
                        value = a_rgb * (1.f - t) + b_rgb * t;
                    };
                    $if (input >= hi) {
                        value = b_rgb;
                    };
                };
            };
            auto rgb = [&] {
                value = make_float3(values.read(node.first).x, values.read(node.second).x, values.read(node.third).x);
            };
            dispatch(
                op, [] {}, dispatch_case(unsigned(VolumeFieldOp::Grid), grid),
                dispatch_case(unsigned(VolumeFieldOp::Remap), remap),
                dispatch_case(unsigned(VolumeFieldOp::ScalarRamp), ramp),
                dispatch_case(unsigned(VolumeFieldOp::ColorRamp), ramp),
                dispatch_case(unsigned(VolumeFieldOp::Rgb), rgb));
            result = table_clamp(value, lower, upper);
            values.write(i, result);
        };
    };
    return result;
}
inline Float3 runtime_field_upper(const FieldTableView &tables, UInt field_id) {
    return table_field(tables, field_id).upper;
}
} // namespace sowilo::dsl::volume
