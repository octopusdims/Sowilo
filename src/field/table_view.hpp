#pragma once
#include "core/dsl_table.hpp"
#include "core/runtime_private_array.hpp"
#include "field/field_record.hpp"
#include "assets/asset_record.hpp"

namespace sowilo {
struct FieldRecordingCapabilities {
    std::uint32_t field_opcode_mask = ~0u;
    std::uint32_t max_field_nodes = 64u;
    bool nonconstant_fields = true;
    bool may_have_field_opcode(unsigned opcode) const { return (field_opcode_mask & (1u << opcode)) != 0u; }
};
// Borrowed immutable buffers and field-local recording bounds. Constructing this
// view does not record expressions, load metadata, or allocate device storage.
struct FieldTableLayout {
    TableDirectoryEntry assets, fields;
};
struct FieldTableView {
    const runes::Buffer<std::uint32_t> &words;
    const runes::Buffer<runes::uint4> &meta;
    const runes::Buffer<runes::float4> &values;
    const FieldRecordingCapabilities &recording;
    FieldTableLayout layout;
};
} // namespace sowilo
namespace sowilo::dsl::volume {
inline Float3 table_transform(const FieldTableView &tables, U row, V3 p, bool point = true) {
    const auto x = tables.values->read(row), y = tables.values->read(row + 1u), z = tables.values->read(row + 2u);
    auto dot = [&](V4 r) {
        Var<float> result =
            extract<0>(p) * extract<0>(r) + extract<1>(p) * extract<1>(r) + extract<2>(p) * extract<2>(r);
        if (point) result.store(result.load() + extract<3>(r));
        return result.load();
    };
    return make_float3(dot(x), dot(y), dot(z));
}
inline UInt4 table_asset(const FieldTableView &tables, U id) {
    return tables.meta->read(tables.layout.assets.read(tables.meta) + id);
}
inline UInt4 table_field(const FieldTableView &tables, U id) {
    return tables.meta->read(tables.layout.fields.read(tables.meta) + id);
}
} // namespace sowilo::dsl::volume
