#pragma once
#include "field/field_record.hpp"
#include "scene/gpu_volume_tables.hpp"
#include "field/arena_nano_reader.hpp"
#include "field/field.hpp"

namespace sowilo::gpu::volume {
inline Bool table_contains(V3 lower, V3 upper, V3 point) {
    return (extract<0>(point) >= extract<0>(lower)) & (extract<0>(point) <= extract<0>(upper)) &
           (extract<1>(point) >= extract<1>(lower)) & (extract<1>(point) <= extract<1>(upper)) &
           (extract<2>(point) >= extract<2>(lower)) & (extract<2>(point) <= extract<2>(upper));
}
inline constexpr float nano_coordinate_limit = 2147483648.f;
inline Bool runtime_nano_index_safe(V3 p) {
    return finite3(p) & (extract<0>(p) >= -nano_coordinate_limit) & (extract<1>(p) >= -nano_coordinate_limit) &
           (extract<2>(p) >= -nano_coordinate_limit) & (extract<0>(p) < nano_coordinate_limit) &
           (extract<1>(p) < nano_coordinate_limit) & (extract<2>(p) < nano_coordinate_limit);
}
inline Float3 table_clamp(V3 value, V3 lower, V3 upper) {
    return make_float3(minimum(maximum(extract<0>(value), extract<0>(lower)), extract<0>(upper)),
                       minimum(maximum(extract<1>(value), extract<1>(lower)), extract<1>(upper)),
                       minimum(maximum(extract<2>(value), extract<2>(lower)), extract<2>(upper)));
}
// The recorded program contains only opcode branches allowed by the validated
// upload summary and two runtime loops. Its IR/resource count is independent of the number of scene fields,
// their nodes, ramps, grids and instances. All input slots precede consumers.
inline Float3 runtime_field_value(const GpuVolumeTables &tables, U field_id, V3 query_point) {
    const auto field = table_field(tables, field_id);
    const auto begin = extract<0>(field), count = extract<1>(field), bounds = extract<2>(field);
    Var<runes::float3> result = xyz(tables.values->read(bounds));
    if (!tables.recording.nonconstant_fields) return result.load();
    if_((extract<3>(field) & volume_table::Constant) == 0u, [&] {
        RuntimePrivateArray<runes::float3> values(runtime_region_storage_capacity(tables.recording.max_field_nodes));
        for_(count, [&](UInt i) {
            const auto a = tables.meta->read(begin + i * volume_table::field_node_meta_stride);
            const auto b = tables.meta->read(begin + i * volume_table::field_node_meta_stride + 1u);
            const auto op = extract<0>(a), row = extract<0>(b);
            const auto lower = xyz(tables.values->read(row)), upper = xyz(tables.values->read(row + 1u));
            const auto params = tables.values->read(row + 2u);
            Var<runes::float3> value = xyz(params);
            if (tables.recording.may_have_field_opcode(unsigned(VolumeFieldOp::Grid)))
                if_(op == unsigned(VolumeFieldOp::Grid), [&] {
                    const auto asset = table_asset(tables, extract<1>(b));
                    const auto asset_value = tables.values->read(extract<3>(asset));
                    value.store(splat(extract<0>(asset_value)));
                    const auto p = table_transform(tables, row + 3u, query_point);
                    const auto safe = runtime_nano_index_safe(p);
                    if_(safe, [&] {
                        ArenaNanoAccessor reader(tables.words, extract<0>(asset), extract<1>(asset));
                        value.store(splat(reader.trilinear(p)));
                    });
                });
            if (tables.recording.may_have_field_opcode(unsigned(VolumeFieldOp::Remap)))
                if_(op == unsigned(VolumeFieldOp::Remap), [&] {
                    value.store(
                        splat(extract<0>(values.read(extract<1>(a))) * extract<0>(params) + extract<1>(params)));
                });
            if (tables.recording.may_have_field_opcode(unsigned(VolumeFieldOp::ScalarRamp)) ||
                tables.recording.may_have_field_opcode(unsigned(VolumeFieldOp::ColorRamp)))
                if_((op == unsigned(VolumeFieldOp::ScalarRamp)) | (op == unsigned(VolumeFieldOp::ColorRamp)), [&] {
                    const auto input = extract<0>(values.read(extract<1>(a)));
                    const auto points = extract<2>(b), points_count = extract<3>(b);
                    const auto first = tables.values->read(points);
                    value.store(make_float3(extract<1>(first), extract<2>(first), extract<3>(first)));
                    for_(points_count - 1u, [&](UInt point) {
                        const auto left = tables.values->read(points + point),
                                   right = tables.values->read(points + point + 1u);
                        const auto lo = extract<0>(left), hi = extract<0>(right);
                        const auto a_rgb = make_float3(extract<1>(left), extract<2>(left), extract<3>(left));
                        const auto b_rgb = make_float3(extract<1>(right), extract<2>(right), extract<3>(right));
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
                });
            if (tables.recording.may_have_field_opcode(unsigned(VolumeFieldOp::Rgb)))
                if_(op == unsigned(VolumeFieldOp::Rgb), [&] {
                    value.store(make_float3(extract<0>(values.read(extract<1>(a))),
                                            extract<0>(values.read(extract<2>(a))),
                                            extract<0>(values.read(extract<3>(a)))));
                });
            result.store(table_clamp(value.load(), lower, upper));
            values.write(i, result.load());
        });
    });
    return result.load();
}
inline Float runtime_field_scalar(const GpuVolumeTables &tables, U field_id, V3 point) {
    return Float{extract<0>(runtime_field_value(tables, field_id, point))};
}
inline Float3 runtime_field_lower(const GpuVolumeTables &tables, U field_id) {
    return xyz(tables.values->read(extract<2>(table_field(tables, field_id))));
}
inline Float3 runtime_field_upper(const GpuVolumeTables &tables, U field_id) {
    return xyz(tables.values->read(extract<2>(table_field(tables, field_id)) + 1u));
}
inline Float3 runtime_material_field_value(const GpuVolumeTables &tables, U field_id, V3 point,
                                           volume_table::MaterialFieldRole role) {
    // field_id must be the current material's field for this role. The upload
    // summary covers that role in every packed material, never a single ID.
    if (!tables.recording.may_have_nonconstant_material_field(role)) return runtime_field_lower(tables, field_id);
    return runtime_field_value(tables, field_id, point);
}
inline Float runtime_material_field_scalar(const GpuVolumeTables &tables, U field_id, V3 point,
                                           volume_table::MaterialFieldRole role) {
    return Float{extract<0>(runtime_material_field_value(tables, field_id, point, role))};
}
// This view belongs to one sorted active slot in an immutable ray frame.
// Its owner invalidates every level whenever the active set is rebuilt.
struct RuntimeDensityCacheView {
    std::array<const RuntimePrivateArray<runes::uint4> *, 3> levels;
    UInt slot;
    ArenaNanoAccessor::State read() const {
        return {levels[0]->read(slot), levels[1]->read(slot), levels[2]->read(slot)};
    }
    void write(const ArenaNanoAccessor::State &state) const {
        for (unsigned i = 0; i < 3; ++i) levels[i]->write(slot, state[i]);
    }
};
inline Float runtime_density(const TableRegion &region, V3 local, const RuntimeDensityCacheView *cache = nullptr,
                             Var<std::uint32_t> *root_searches = nullptr) {
    Var<float> result = 1.f;
    if (!region.tables.recording.may_have_region(volume_table::Grid)) return result.load();
    if_(region.has(volume_table::Grid), [&] {
        result.store(0.f);
        if_(runtime_nano_index_safe(local), [&] {
            const auto asset = table_asset(region.tables, region.density_asset);
            ArenaNanoAccessor reader(region.tables.words, extract<0>(asset), extract<1>(asset), root_searches);
            if (cache) reader.restore(cache->read());
            result.store(reader.trilinear(local) * extract<3>(region.support_min()));
            if (cache) cache->write(reader.state());
        });
    });
    return result.load();
}
inline Float3 runtime_extinction(const TableRegion &region, V3 local, F density) {
    Var<runes::float3> result = xyz(region.sigma_a()) + xyz(region.sigma_s());
    if (region.tables.recording.may_have_region(volume_table::Material))
        if_(region.has(volume_table::Material), [&] {
            result.store(runtime_material_field_value(region.tables, extract<0>(region.material()), local,
                                                      volume_table::MaterialFieldRole::Extinction));
        });
    return scale(result.load(), density);
}
inline Float3 runtime_scattering(const TableRegion &region, V3 local, F density) {
    Var<runes::float3> result = scale(xyz(region.sigma_s()), density);
    if (region.tables.recording.may_have_region(volume_table::Material))
        if_(region.has(volume_table::Material), [&] {
            result.store(runtime_extinction(region, local, density) *
                         runtime_material_field_value(region.tables, extract<1>(region.material()), local,
                                                      volume_table::MaterialFieldRole::Albedo));
        });
    return result.load();
}
} // namespace sowilo::gpu::volume
