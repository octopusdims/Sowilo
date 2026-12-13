#pragma once
#include "core/dsl_math.hpp"
#include "core/runtime_private_array.hpp"
#include "field/field_record.hpp"
#include <runes/runtime/buffer.hpp>

namespace sowilo {
struct FieldRecordingCapabilities {
    std::uint32_t max_field_nodes = 64u;
};
struct FieldProgramResources {
    runes::ImmutableBuffer<std::uint32_t> words;
    runes::ImmutableBuffer<GridStorage> assets;
    runes::ImmutableBuffer<FieldProgram> fields;
    runes::ImmutableBuffer<FieldInstruction> instructions;
    runes::ImmutableBuffer<FieldRampPoint> ramps;
};
struct FieldTableView {
    const FieldProgramResources &programs;
    const FieldRecordingCapabilities &recording;
};
} // namespace sowilo
namespace sowilo::dsl::volume {
// Preserve the affine dot products and translation order used by ray/field queries.
inline Float3 table_transform(Value<runes::float4x4> matrix, Float3 p, bool point = true) {
    const auto component = [&]<unsigned Row>() {
        const auto axis = make_float3(extract<Row>(extract<0>(matrix)), extract<Row>(extract<1>(matrix)),
                                      extract<Row>(extract<2>(matrix)));
        const auto linear = dot(p, axis);
        return point ? linear + extract<Row>(extract<3>(matrix)) : linear;
    };
    return make_float3(component.template operator()<0>(), component.template operator()<1>(),
                       component.template operator()<2>());
}
inline auto table_asset(const FieldTableView &tables, UInt id) { return tables.programs.assets->read(id); }
inline auto table_field(const FieldTableView &tables, UInt id) { return tables.programs.fields->read(id); }
} // namespace sowilo::dsl::volume
