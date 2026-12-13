#pragma once
#include "core/shader.hpp"
#include "medium/data_view.hpp"
#include "field/field_runtime.hpp"

namespace sowilo::dsl::volume {
inline Float3 runtime_material_field_value(const MediumTableView &tables, UInt field_id, Float3 point) {
    return runtime_field_value(tables, field_id, point);
}
inline Float runtime_material_field_scalar(const MediumTableView &tables, UInt field_id, Float3 point) {
    return Float{runtime_material_field_value(tables, field_id, point).x};
}
// This view belongs to one sorted active slot in an immutable ray frame.
// Its owner invalidates every level whenever the active set is rebuilt.
using RuntimeDensityCacheView = decltype(std::declval<runes::PrivateArray<NanoAccessorState>>()[0u]);
inline Float runtime_density(const MediumDataView &region, Float3 local, const RuntimeDensityCacheView *cache = nullptr,
                             Var<std::uint32_t> *root_searches = nullptr) {
    Var result = 1.f;
    $if (region.has(volume_table::Grid)) {
        result = 0.f;
        $if (runtime_nano_index_safe(local)) {
            const auto asset = table_asset(region.tables, region.medium.density_asset);
            ArenaNanoAccessor reader(region.tables.programs.fields.words, asset.base_byte, asset.root_byte,
                                     root_searches);
            if (cache) reader.state = cache->load();
            result = reader.trilinear(local) * region.medium.density_scale;
            if (cache) cache->store(reader.state);
        };
    };
    return result;
}
inline Float3 runtime_extinction(const MediumDataView &region, Float3 local, Float density) {
    Var result = region.medium.sigma_a + region.medium.sigma_s;
    $if (region.has(volume_table::Material)) {
        result = runtime_material_field_value(region.tables, region.material().extinction, local);
    };
    return result * density;
}
inline Float3 runtime_scattering(const MediumDataView &region, Float3 local, Float density) {
    Var result = region.medium.sigma_s * density;
    $if (region.has(volume_table::Material)) {
        result = runtime_extinction(region, local, density) *
                 runtime_material_field_value(region.tables, region.material().albedo, local);
    };
    return result;
}
} // namespace sowilo::dsl::volume
