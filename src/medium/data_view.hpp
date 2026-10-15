#pragma once
#include "field/table_view.hpp"
#include "medium/local_record.hpp"
#include "medium/material_record.hpp"
#include "medium/cell_record.hpp"
#include <array>

namespace sowilo {
struct MediumRecordingCapabilities : FieldRecordingCapabilities {
    std::uint32_t region_flags = ~0u;
    bool dual_hg = true, rayleigh = true;
    std::array<bool, 5> nonconstant_material_fields{true, true, true, true, true};
    bool may_have_region(unsigned mask) const { return (region_flags & mask) != 0u; }
    bool may_have_nonconstant_material_field(volume_table::MaterialFieldRole role) const {
        return nonconstant_material_fields[static_cast<unsigned>(role)];
    }
};
struct MediumTableLayout {
    FieldTableLayout fields;
    TableDirectoryEntry materials, blackbody;
};
struct MediumTableView {
    const runes::Buffer<std::uint32_t> &words;
    const runes::Buffer<runes::uint4> &meta;
    const runes::Buffer<runes::float4> &values;
    const MediumRecordingCapabilities &recording;
    MediumTableLayout layout;
    operator FieldTableView() const { return {words, meta, values, recording, layout.fields}; }
};
} // namespace sowilo
namespace sowilo::gpu::volume {
// Borrow only already-loaded local-medium metadata. Identity, placement and
// activation stay with the scene query; the caller owns these snapshots.
struct MediumDataView {
    MediumTableView tables;
    const UInt &flags, &material_id, &density_asset, &cells, &cell_count, &value_base, &temperature_asset;
    Bool has(unsigned mask) const { return (flags & mask) != 0u; }
    Float4 value(unsigned row) const { return tables.values->read(value_base + row); }
    Float4 support_min() const { return value(volume_table::region_support_min); }
    Float4 support_max() const { return value(volume_table::region_support_max); }
    Float4 control_min() const { return value(volume_table::region_control_min); }
    Float4 control_max() const { return value(volume_table::region_control_max); }
    Float4 sigma_a() const { return value(volume_table::region_sigma_a); }
    Float4 sigma_s() const { return value(volume_table::region_sigma_s); }
    Float4 emission() const { return value(volume_table::region_emission); }
    Float4 temperature_properties() const { return value(volume_table::region_temperature); }
    Float3 to_temperature(V3 p, bool point = true) const {
        return table_transform(tables, value_base + volume_table::region_local_to_temperature, p, point);
    }
    UInt4 material(unsigned row = 0) const {
        // Keep the header load before index arithmetic, but extract its base
        // at the original expression point to preserve the recorded graph.
        const auto header = tables.meta->read(tables.layout.materials.row);
        return tables.meta->read(tables.layout.materials.component_value(header) +
                                 material_id * volume_table::material_meta_stride + row);
    }
    UInt4 cell(U index) const { return tables.meta->read(cells + index); }
    Float4 cell_value(U index, unsigned row) const { return tables.values->read(extract<1>(cell(index)) + row); }
    Float3 extinction_proxy() const {
        Var<runes::float3> result = xyz(sigma_a()) + xyz(sigma_s());
        if (tables.recording.may_have_region(volume_table::Material))
            if_(has(volume_table::Material),
                [&] { result.store(xyz(tables.values->read(extract<3>(material(1)) + 2u))); });
        return result.load();
    }
    Float3 extinction_upper() const { return xyz(cell_value(UInt{0u}, volume_table::cell_extinction_upper)); }
    Float3 extinction_lower() const { return xyz(cell_value(UInt{0u}, volume_table::cell_extinction_lower)); }
    Bool extinction_constant() const { return !has(volume_table::Grid | volume_table::ExtinctionVarying); }
    Bool scattering_constant() const {
        return !has(volume_table::Grid | volume_table::ExtinctionVarying | volume_table::ScatteringVarying);
    }
    Bool emission_constant() const { return !has(volume_table::Grid | volume_table::EmissionVarying); }
};
} // namespace sowilo::gpu::volume
