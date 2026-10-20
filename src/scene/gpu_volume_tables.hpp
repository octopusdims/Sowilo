#pragma once
#include "medium/data_view.hpp"
#include "scene/region_record.hpp"
#include "scene/volume_package_layout.hpp"
#include "light/emitter_record.hpp"

namespace sowilo {
// Derived only from final validated tables; manual tables keep all paths.
struct VolumeRecordingCapabilities : MediumRecordingCapabilities {
    std::uint32_t region_count = volume_table::logical_region_limit;
    bool may_overflow_region_cache = true;
    bool may_have_positive_heterogeneous_extinction = true;
};
// Scene owns the immutable shared buffers; domain views borrow them without
// extra uploads or recording work. Offsets use rows, NanoVDB addresses bytes.
inline constexpr MediumTableLayout scene_volume_layout{{{1u, 0u}, {1u, 2u}}, {0u, 2u}, {2u, 2u}};
struct GpuVolumeTables {
    runes::Buffer<std::uint32_t> words;
    runes::Buffer<runes::uint4> meta;
    runes::Buffer<runes::float4> values;
    VolumeRecordingCapabilities recording;
    operator FieldTableView() const { return {words, meta, values, recording, scene_volume_layout.fields}; }
    operator MediumTableView() const { return {words, meta, values, recording, scene_volume_layout}; }
};
} // namespace sowilo
namespace sowilo::dsl::volume {
// This view is entirely addressed by expressions. It never contains or
// dispatches over captured host GpuVolume objects.
struct TableRegion {
    const GpuVolumeTables &tables;
    UInt id, flags, medium_id, material_id, density_asset, cells, cell_count, value_base, temperature_asset;

  private:
    struct Metadata {
        UInt4 identity, storage;
    };
    static Metadata read_metadata(const GpuVolumeTables &tables, U index) {
        const auto header = tables.meta->read(0u);
        const auto base = extract<0>(header) + index * volume_table::region_meta_stride;
        return {tables.meta->read(base), tables.meta->read(base + 1u)};
    }
    TableRegion(const GpuVolumeTables &tables, U index, const Metadata &meta)
        : tables(tables), id(index), flags(extract<0>(meta.identity)), medium_id(extract<1>(meta.identity)),
          material_id(extract<2>(meta.identity)), density_asset(extract<3>(meta.identity)),
          cells(extract<0>(meta.storage)), cell_count(extract<1>(meta.storage)), value_base(extract<2>(meta.storage)),
          temperature_asset(extract<3>(meta.storage)) {}

  public:
    // Every metadata value is read exactly once at construction. Copies retain
    // those snapshots and record no metadata loads or writable device locals.
    explicit TableRegion(const GpuVolumeTables &tables, U index)
        : TableRegion(tables, index, read_metadata(tables, index)) {}
    MediumDataView local_medium() const {
        return {static_cast<MediumTableView>(tables), flags, material_id, density_asset,
                cells, cell_count, value_base, temperature_asset};
    }
    operator MediumDataView() const { return local_medium(); }
    Bool has(unsigned mask) const { return local_medium().has(mask); }
    Float4 value(unsigned row) const { return local_medium().value(row); }
    Float3 to_local(V3 p, bool point = true) const { return table_transform(tables, value_base, p, point); }
    Float3 to_world(V3 p, bool point = true) const {
        return table_transform(tables, value_base + volume_table::region_local_to_world, p, point);
    }
    Float4 support_min() const { return local_medium().support_min(); }
    Float4 support_max() const { return local_medium().support_max(); }
    Float4 control_min() const { return local_medium().control_min(); }
    Float4 control_max() const { return local_medium().control_max(); }
    Float4 sigma_a() const { return local_medium().sigma_a(); }
    Float4 sigma_s() const { return local_medium().sigma_s(); }
    Float4 emission() const { return local_medium().emission(); }
    UInt4 material(unsigned row = 0) const { return local_medium().material(row); }
    UInt4 cell(U index) const { return local_medium().cell(index); }
    Float4 cell_value(U index, unsigned row) const { return local_medium().cell_value(index, row); }
    Float3 extinction_proxy() const { return local_medium().extinction_proxy(); }
    Float3 extinction_upper() const { return local_medium().extinction_upper(); }
    Float3 extinction_lower() const { return local_medium().extinction_lower(); }
    Bool extinction_constant() const { return local_medium().extinction_constant(); }
    Bool scattering_constant() const { return local_medium().scattering_constant(); }
    Bool emission_constant() const { return local_medium().emission_constant(); }

};
} // namespace sowilo::dsl::volume
