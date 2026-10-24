#pragma once
#include "medium/data_view.hpp"
#include "field/field_runtime.hpp"

namespace sowilo::dsl::volume {
inline Float3 runtime_material_field_value(const MediumTableView &tables, U field_id, V3 point) {
    return runtime_field_value(tables, field_id, point);
}
inline Float runtime_material_field_scalar(const MediumTableView &tables, U field_id, V3 point) {
    return Float{extract<0>(runtime_material_field_value(tables, field_id, point))};
}
// This view belongs to one sorted active slot in an immutable ray frame.
// Its owner invalidates every level whenever the active set is rebuilt.
struct RuntimeDensityCacheView {
    std::array<const runes::PrivateArray<runes::uint4> *, 3> levels;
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
    if_(region.has(volume_table::Grid), [&] {
        result.store(0.f);
        if_(runtime_nano_index_safe(local), [&] {
            const auto asset = table_asset(region.tables, region.medium.density_asset);
            ArenaNanoAccessor reader(region.tables.programs.fields.words, asset.base_byte, asset.root_byte,
                                     root_searches);
            if (cache) reader.restore(cache->read());
            result.store(reader.trilinear(local) * region.medium.density_scale);
            if (cache) cache->write(reader.state());
        });
    });
    return result.load();
}
inline Float3 runtime_extinction(const MediumDataView &region, V3 local, F density) {
    Var<runes::float3> result = region.medium.sigma_a + region.medium.sigma_s;
    if_(region.has(volume_table::Material),
        [&] { result.store(runtime_material_field_value(region.tables, region.material().extinction, local)); });
    return scale(result.load(), density);
}
inline Float3 runtime_scattering(const MediumDataView &region, V3 local, F density) {
    Var<runes::float3> result = scale(region.medium.sigma_s, density);
    if_(region.has(volume_table::Material), [&] {
        result.store(runtime_extinction(region, local, density) *
                     runtime_material_field_value(region.tables, region.material().albedo, local));
    });
    return result.load();
}
} // namespace sowilo::dsl::volume
