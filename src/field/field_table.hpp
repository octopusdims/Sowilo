#pragma once
#include "assets/asset_table.hpp"
#include "field/field.hpp"
#include "field/field_record.hpp"
#include <bit>

namespace sowilo {
using FieldKey = std::pair<const VolumeField *, std::array<float, 16>>;
struct FieldTableCursor {
    HostFieldTables &out;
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
    auto &field_rows = out.fields;
    auto &constants = cursor.constants;
    auto &fields = cursor.fields;
    validate_volume_field(field);
    const FieldKey key{field.get(), runes::matrix_to_rows(frame)};
    if (field->constant()) {
        const auto v = field->constant_value();
        const std::array bits{unsigned(field->type), std::bit_cast<unsigned>(v[0]), std::bit_cast<unsigned>(v[1]),
                              std::bit_cast<unsigned>(v[2])};
        if (const auto found = constants.find(bits); found != constants.end()) return found->second;
        const auto id = index(field_rows.size());
        field_rows.push_back({0, 0, (field->type == VolumeFieldType::Scalar ? Scalar : 0u) | Constant, v, v});
        constants.emplace(bits, id);
        cursor.field_bytes += runes::data_layout<FieldProgram>().size;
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
    const auto begin = index(out.instructions.size());
    for (unsigned i = 0; i < ordered.size(); ++i) {
        const auto &f = *ordered[i];
        const auto parameters =
            f.op == VolumeFieldOp::Remap && !f.constant() ? Vec3{f.scale, f.offset, 0} : f.constant_value();
        const auto matrix =
            f.op == VolumeFieldOp::Grid && !f.constant() ? field_matrix(f.binding, frame) : runes::identity_matrix<4>();
        std::uint32_t asset = ~0u, ramp = 0, count = 0;
        if (f.op == VolumeFieldOp::Grid && !f.constant()) asset = encode_asset(cursor.assets, *f.binding.asset);
        if (!f.constant() && (f.op == VolumeFieldOp::ScalarRamp || f.op == VolumeFieldOp::ColorRamp)) {
            ramp = index(out.ramps.size());
            for (const auto &p : f.scalar_points) out.ramps.push_back({p.position, {p.value, p.value, p.value}});
            for (const auto &p : f.color_points) out.ramps.push_back({p.position, p.value});
            count = index(out.ramps.size()) - ramp;
        }
        std::array<unsigned, 3> input{};
        if (!f.constant())
            for (unsigned j = 0; j < 3; ++j)
                if (f.inputs[j]) input[j] = nodes.at(f.inputs[j].get());
        out.instructions.push_back({.operation = unsigned(f.constant() ? VolumeFieldOp::Constant : f.op),
                                    .first = input[0],
                                    .second = input[1],
                                    .third = input[2],
                                    .asset = asset,
                                    .ramp_begin = ramp,
                                    .ramp_count = count,
                                    .lower = f.lower,
                                    .upper = f.upper,
                                    .parameters = parameters,
                                    .to_index = matrix});
    }
    const auto id = index(field_rows.size());
    field_rows.push_back({begin, index(ordered.size()), field->type == VolumeFieldType::Scalar ? Scalar : 0u,
                          field->lower, field->upper});
    fields.emplace(key, id);
    std::uint64_t ramp_rows = 0;
    for (const auto &node : ordered)
        if (!node->constant()) ramp_rows += node->scalar_points.size() + node->color_points.size();
    cursor.field_bytes += runes::data_layout<FieldProgram>().size +
                          ordered.size() * runes::data_layout<FieldInstruction>().size +
                          ramp_rows * runes::data_layout<FieldRampPoint>().size;
    return id;
}
} // namespace sowilo
