#pragma once
#include "core/runes.hpp"
#include "field/table_view.hpp"

namespace sowilo {
// Publication is the only point that declares lifetime immutability. Runes
// converts registered records and retains bounded facts; voxel bytes stay opaque.
inline FieldProgramResources upload_field_programs(const runes::Device &device, const HostFieldTables &host) {
    return {
        check_runes(device.create_immutable_buffer<std::uint32_t>(host.words, runes::ImmutableBufferPolicy::opaque)),
        check_runes(device.create_immutable_buffer<GridStorage>(host.assets)),
        check_runes(device.create_immutable_buffer<FieldProgram>(host.fields)),
        check_runes(device.create_immutable_buffer<FieldInstruction>(host.instructions)),
        check_runes(device.create_immutable_buffer<FieldRampPoint>(host.ramps))};
}
} // namespace sowilo
