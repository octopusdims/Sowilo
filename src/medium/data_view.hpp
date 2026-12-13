#pragma once
#include "core/shader.hpp"
#include "field/table_view.hpp"
#include "medium/material_record.hpp"
#include "medium/local_record.hpp"

namespace sowilo {
using MediumRecordingCapabilities = FieldRecordingCapabilities;
struct MediumProgramResources {
    FieldProgramResources fields;
    runes::ImmutableBuffer<MediumProgram> materials;
    runes::ImmutableBuffer<MediumCell> cells;
    runes::ImmutableBuffer<runes::float3> blackbody;
};
struct MediumTableView {
    const MediumProgramResources &programs;
    const MediumRecordingCapabilities &recording;
    operator FieldTableView() const { return {programs.fields, recording}; }
};
} // namespace sowilo
namespace sowilo::dsl::volume {
struct MediumDataView {
    MediumTableView tables;
    Value<MediumInstance> medium;
    Bool has(unsigned mask) const { return (medium.flags & mask) != 0u; }
    auto material() const { return tables.programs.materials->read(medium.material); }
    auto cell(UInt index) const { return tables.programs.cells->read(medium.cells + index); }
    Float3 to_temperature(Float3 p, bool point = true) const {
        return table_transform(medium.to_temperature, p, point);
    }
    Float3 extinction_proxy() const {
        Var result = medium.sigma_a + medium.sigma_s;
        $if (has(volume_table::Material)) {
            result = material().extinction_mean;
        };
        return result;
    }
    Float3 extinction_upper() const { return cell(UInt{0u}).extinction_upper; }
    Float3 extinction_lower() const { return cell(UInt{0u}).extinction_lower; }
    Bool extinction_constant() const { return !has(volume_table::Grid | volume_table::ExtinctionVarying); }
    Bool scattering_constant() const {
        return !has(volume_table::Grid | volume_table::ExtinctionVarying | volume_table::ScatteringVarying);
    }
    Bool emission_constant() const { return !has(volume_table::Grid | volume_table::EmissionVarying); }
};
} // namespace sowilo::dsl::volume
