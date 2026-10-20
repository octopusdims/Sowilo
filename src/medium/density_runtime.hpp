#pragma once
#include "medium/data_view.hpp"
#include "field/field_runtime.hpp"

namespace sowilo::dsl::volume {
inline Float3 runtime_material_field_value(const MediumTableView &tables, U field_id, V3 point,
                                           volume_table::MaterialFieldRole role) {
    // field_id must be the current material's field for this role. The upload
    // summary covers that role in every packed material, never a single ID.
    if (!tables.recording.may_have_nonconstant_material_field(role)) return runtime_field_lower(tables, field_id);
    return runtime_field_value(tables, field_id, point);
}
inline Float runtime_material_field_scalar(const MediumTableView &tables, U field_id, V3 point,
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
inline Float runtime_density(const MediumDataView &region, V3 local, const RuntimeDensityCacheView *cache = nullptr,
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
inline Float3 runtime_extinction(const MediumDataView &region, V3 local, F density) {
    Var<runes::float3> result = xyz(region.sigma_a()) + xyz(region.sigma_s());
    if (region.tables.recording.may_have_region(volume_table::Material))
        if_(region.has(volume_table::Material), [&] {
            result.store(runtime_material_field_value(region.tables, extract<0>(region.material()), local,
                                                      volume_table::MaterialFieldRole::Extinction));
        });
    return scale(result.load(), density);
}
inline Float3 runtime_scattering(const MediumDataView &region, V3 local, F density) {
    Var<runes::float3> result = scale(xyz(region.sigma_s()), density);
    if (region.tables.recording.may_have_region(volume_table::Material))
        if_(region.has(volume_table::Material), [&] {
            result.store(runtime_extinction(region, local, density) *
                         runtime_material_field_value(region.tables, extract<1>(region.material()), local,
                                                      volume_table::MaterialFieldRole::Albedo));
        });
    return result.load();
}
} // namespace sowilo::dsl::volume
