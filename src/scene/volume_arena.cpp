#include "scene/volume_arena.hpp"
#include "medium/upload_programs.hpp"
#include <algorithm>

namespace sowilo {
VolumeTables upload_volume_tables(const runes::Device &device, const ValidatedHostVolumeTables &validated) {
    const auto &host = validated.tables();
    VolumeRecordingCapabilities recording;
    recording.max_field_nodes = 0u;
    recording.region_count = index(host.region_records.size());
    recording.may_overflow_region_cache = recording.region_count > volume_table::logical_region_limit;
    for (const auto &field : host.fields) recording.max_field_nodes = std::max(recording.max_field_nodes, field.count);
    return {upload_medium_programs(device, host),
            check_runes(device.create_immutable_buffer<VolumeRegion>(host.region_records)),
            check_runes(device.create_immutable_buffer<VolumeEmitter>(host.emitters)),
            check_runes(device.create_immutable_buffer<EmissionNode>(host.emitter_nodes)), recording};
}
VolumeTables upload_volume_tables(const runes::Device &device, HostVolumeTables tables) {
    return upload_volume_tables(device, ValidatedHostVolumeTables(std::move(tables)));
}
} // namespace sowilo
