#pragma once
#include "field/field_table.hpp"
#include "medium/phase_descriptor.hpp"

namespace sowilo {
inline std::uint32_t encode_material(VolumeTableCursor &cursor, const MediumMaterial &material, const Mat4 &frame) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &material_rows = cursor.material_rows;
    auto &materials = cursor.materials;
    const MaterialKey key{&material, frame.values};
    if (const auto found = materials.find(key); found != materials.end()) return found->second;
    const auto extinction =
        material.extinction_field ? material.extinction_field : field_constant(material.extinction);
    const auto e = encode_field(cursor, extinction, frame), a = encode_field(cursor, material.albedo, frame);
    MediumPhase phase;
    if (material.phase)
        phase = *material.phase;
    else
        phase.g1 = material.anisotropy;
    validate_phase_descriptor(phase);
    const auto g1 = encode_field(cursor, phase.g1, frame),
               g2 = phase.kind == PhaseKind::DualHg ? encode_field(cursor, phase.g2, frame) : invalid;
    const auto weight = encode_field(cursor, phase.kind == PhaseKind::DualHg ? phase.weight : field_constant(1.f), frame);
    const auto id = index(material_rows.size() / material_meta_stride), value = index(out.values.size());
    material_rows.push_back({e, a, g1, g2});
    material_rows.push_back({weight, unsigned(phase.kind), 0, value});
    const auto lo = material_extinction_lower(material), hi = material_extinction_upper(material);
    out.values.push_back(row(lo));
    out.values.push_back(row(hi));
    out.values.push_back(row(midpoint(lo, hi)));
    materials.emplace(key, id);
    return id;
}
} // namespace sowilo
