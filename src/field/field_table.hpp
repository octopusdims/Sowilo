#pragma once
#include "assets/asset_table.hpp"
#include "field/field.hpp"
#include "field/field_record.hpp"
#include <bit>

namespace sowilo {
using FieldKey = std::pair<const VolumeField *, std::array<float, 16>>;
struct FieldTableCursor {
    PackedTableStorage &out;
    std::vector<runes::uint4> &field_rows;
    std::map<FieldKey, std::uint32_t> &fields;
    std::map<std::array<std::uint32_t, 4>, std::uint32_t> &constants;
    std::uint64_t &field_bytes;
    AssetTableCursor assets;
};
inline Mat4 field_matrix(const FieldBinding &b, const Mat4 &query) {
    return rounded(multiply(multiply(inverse_double(b.asset->index_to_object), inverse_double(b.field_to_material)),
                            double_matrix(query)));
}

inline std::uint32_t encode_field(FieldTableCursor cursor, const VolumeFieldRef &field, const Mat4 &frame) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &field_rows = cursor.field_rows;
    auto &constants = cursor.constants;
    auto &fields = cursor.fields;
    validate_volume_field(field);
    const FieldKey key{field.get(), runes::matrix_to_rows(frame)};
    if (field->constant()) {
        const auto v = field->constant_value();
        const std::array bits{unsigned(field->type), std::bit_cast<unsigned>(v[0]), std::bit_cast<unsigned>(v[1]),
                              std::bit_cast<unsigned>(v[2])};
        if (const auto found = constants.find(bits); found != constants.end()) return found->second;
        const auto id = index(field_rows.size()), value = index(out.values.size());
        out.values.push_back(row(v));
        out.values.push_back(row(v));
        field_rows.push_back({0, 0, value, (field->type == VolumeFieldType::Scalar ? Scalar : 0u) | Constant});
        constants.emplace(bits, id);
        cursor.field_bytes += sizeof(runes::uint4) + 2 * sizeof(runes::float4);
        return id;
    }
    if (const auto found = fields.find(key); found != fields.end()) return found->second;
    std::vector<VolumeFieldRef> ordered;
    std::map<const VolumeField *, unsigned> nodes;
    auto order = [&](auto &self, const VolumeFieldRef &f) -> unsigned {
        if (const auto found = nodes.find(f.get()); found != nodes.end()) return found->second;
        if (!f->constant())
            for (const auto &input : f->inputs)
                if (input) self(self, input);
        const auto id = index(ordered.size());
        ordered.push_back(f);
        nodes.emplace(f.get(), id);
        return id;
    };
    order(order, field);
    const auto begin = index(out.meta.size());
    out.meta.resize(out.meta.size() + ordered.size() * field_node_meta_stride);
    for (unsigned i = 0; i < ordered.size(); ++i) {
        const auto &f = *ordered[i];
        const auto value = index(out.values.size());
        out.values.push_back(row(f.lower));
        out.values.push_back(row(f.upper));
        out.values.push_back(f.op == VolumeFieldOp::Remap && !f.constant() ? runes::float4{f.scale, f.offset, 0, 0}
                                                                           : row(f.constant_value()));
        const auto matrix = f.op == VolumeFieldOp::Grid && !f.constant() ? field_matrix(f.binding, frame) : runes::identity_matrix<4>();
        add_matrix(out, matrix);
        std::uint32_t asset = ~0u, ramp = 0, count = 0;
        if (f.op == VolumeFieldOp::Grid && !f.constant()) asset = encode_asset(cursor.assets, *f.binding.asset);
        if (!f.constant() && (f.op == VolumeFieldOp::ScalarRamp || f.op == VolumeFieldOp::ColorRamp)) {
            ramp = index(out.values.size());
            for (const auto &p : f.scalar_points) out.values.push_back({p.position, p.value, p.value, p.value});
            for (const auto &p : f.color_points)
                out.values.push_back({p.position, p.value[0], p.value[1], p.value[2]});
            count = index(out.values.size()) - ramp;
        }
        std::array<unsigned, 3> input{};
        if (!f.constant())
            for (unsigned j = 0; j < 3; ++j)
                if (f.inputs[j]) input[j] = nodes.at(f.inputs[j].get());
        const auto meta = begin + i * field_node_meta_stride;
        out.meta[meta] = {unsigned(f.constant() ? VolumeFieldOp::Constant : f.op), input[0], input[1], input[2]};
        out.meta[meta + 1] = {value, asset, ramp, count};
    }
    const auto id = index(field_rows.size()), value = index(out.values.size());
    out.values.push_back(row(field->lower));
    out.values.push_back(row(field->upper));
    field_rows.push_back(
        {begin, index(ordered.size()), value, field->type == VolumeFieldType::Scalar ? Scalar : 0u});
    fields.emplace(key, id);
    std::uint64_t ramp_rows = 0;
    for (const auto &node : ordered)
        if (!node->constant()) ramp_rows += node->scalar_points.size() + node->color_points.size();
    cursor.field_bytes += sizeof(runes::uint4) + ordered.size() * field_node_meta_stride * sizeof(runes::uint4) +
                       (ordered.size() * field_node_value_stride + 2 + ramp_rows) * sizeof(runes::float4);
    return id;
}
} // namespace sowilo
