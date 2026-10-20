#include "scene/volume_arena.hpp"
#include "medium/phase_descriptor.hpp"
#include <algorithm>
#include <bit>

namespace sowilo {
namespace {
VolumeRecordingCapabilities recording_capabilities(const HostVolumeTables &tables) {
    VolumeRecordingCapabilities recording;
    recording.region_flags = 0u;
    recording.field_opcode_mask = 0u;
    recording.nonconstant_fields = false;
    recording.nonconstant_material_fields.fill(false);
    recording.dual_hg = false;
    recording.rayleigh = false;
    recording.max_field_nodes = 0u;
    const auto &regions = tables.meta[0], &fields = tables.meta[1];
    recording.region_count = regions[1];
    recording.may_overflow_region_cache = regions[1] > volume_table::logical_region_limit;
    recording.may_have_positive_heterogeneous_extinction = false;
    constexpr unsigned known_region_flags =
        volume_table::Grid | volume_table::Material | volume_table::Unbounded | volume_table::Emissive |
        volume_table::Thermal | volume_table::ExtinctionVarying | volume_table::ScatteringVarying |
        volume_table::EmissionVarying | volume_table::TemperatureVarying | volume_table::ScatteringSupport;
    for (unsigned i = 0; i < regions[1]; ++i) {
        const auto region = regions[0] + i * volume_table::region_meta_stride;
        const auto flags = tables.meta[region][0];
        recording.region_flags |= flags;
        // Unknown flags cannot certify the absence of heterogeneous extinction.
        if (flags & ~known_region_flags) recording.may_have_positive_heterogeneous_extinction = true;
        if (flags & (volume_table::Grid | volume_table::ExtinctionVarying)) {
            const auto &cells = tables.meta[region + 1u];
            for (unsigned j = 0; j < cells[1]; ++j) {
                const auto &upper = tables.values[tables.meta[cells[0] + j][1]];
                // Validation established finite nonnegative upper bounds. Test
                // exact signed zero bits so even positive subnormals retain the
                // generic path, independently of host floating-point FTZ/DAZ.
                constexpr std::uint32_t float_magnitude_mask = 0x7fffffffu;
                for (unsigned c = 0; c < 3; ++c)
                    if ((std::bit_cast<std::uint32_t>(upper[c]) & float_magnitude_mask) != 0u)
                        recording.may_have_positive_heterogeneous_extinction = true;
            }
        }
    }
    for (unsigned i = 0; i < fields[3]; ++i) {
        const auto &field = tables.meta[fields[2] + i];
        recording.nonconstant_fields |= (field[3] & volume_table::Constant) == 0u;
        recording.max_field_nodes = std::max(recording.max_field_nodes, field[1]);
        for (unsigned j = 0; j < field[1]; ++j)
            recording.field_opcode_mask |= 1u << tables.meta[field[0] + j * volume_table::field_node_meta_stride][0];
    }
    auto material_role = [&](volume_table::MaterialFieldRole role, unsigned field) {
        const auto &descriptor = tables.meta[fields[2] + field];
        recording.nonconstant_material_fields[static_cast<unsigned>(role)] |=
            (descriptor[3] & volume_table::Constant) == 0u;
    };
    for (unsigned i = 0; i < regions[3]; ++i) {
        const auto &a = tables.meta[regions[2] + i * volume_table::material_meta_stride];
        const auto &b = tables.meta[regions[2] + i * volume_table::material_meta_stride + 1u];
        recording.dual_hg |= b[1] == unsigned(PhaseKind::DualHg);
        recording.rayleigh |= b[1] == unsigned(PhaseKind::Rayleigh);
        material_role(volume_table::MaterialFieldRole::Extinction, a[0]);
        material_role(volume_table::MaterialFieldRole::Albedo, a[1]);
        material_role(volume_table::MaterialFieldRole::G1, a[2]);
        if (b[1] == unsigned(PhaseKind::DualHg)) material_role(volume_table::MaterialFieldRole::G2, a[3]);
        material_role(volume_table::MaterialFieldRole::Weight, b[0]);
    }
    return recording;
}
} // namespace
GpuVolumeTables upload_volume_tables(const runes::Device &device, const ValidatedHostVolumeTables &validated) {
    const auto &owned = validated.tables();
    const auto recording = recording_capabilities(owned);
    return {check_runes(device.create_buffer<std::uint32_t>(owned.words), "upload volume NanoVDB arena"),
            check_runes(device.create_buffer<runes::uint4>(owned.meta), "upload volume index tables"),
            check_runes(device.create_buffer<runes::float4>(owned.values), "upload volume value tables"), recording};
}
GpuVolumeTables upload_volume_tables(const runes::Device &device, HostVolumeTables tables) {
    return upload_volume_tables(device, ValidatedHostVolumeTables(std::move(tables)));
}
} // namespace sowilo
