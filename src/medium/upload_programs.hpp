#pragma once
#include "field/upload_fields.hpp"
#include "medium/data_view.hpp"
namespace sowilo {
inline MediumProgramResources upload_medium_programs(const runes::Device &device, const HostMediumTables &host) {
    return {upload_field_programs(device, host),
            check_runes(device.create_immutable_buffer<MediumProgram>(host.materials)),
            check_runes(device.create_immutable_buffer<MediumCell>(host.cells)),
            check_runes(device.create_immutable_buffer<runes::float3>(host.blackbody))};
}
} // namespace sowilo
