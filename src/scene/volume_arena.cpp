#include "scene/volume_arena.hpp"
#include "core/spectral_resources.hpp"
#include "medium/upload_programs.hpp"
#include <algorithm>

namespace sowilo {
VolumeTables upload_volume_tables(const runes::Device &device, const ValidatedHostVolumeTables &validated) {
    const auto &host = validated.tables();
    VolumeRecordingCapabilities recording;
    recording.max_field_nodes = 0u;
    recording.region_count = index(host.region_records.size());
    recording.may_overflow_region_cache = recording.region_count > volume_table::logical_region_limit;
    recording.spectral_spatial = host.spectral_spatial;
    if (recording.spectral_spatial)
        recording.spectral_thermal = std::any_of(host.region_records.begin(), host.region_records.end(), [](const auto &r) {
            return (r.medium.flags & volume_table::Thermal) != 0u;
        });
    for (const auto &field : host.fields) recording.max_field_nodes = std::max(recording.max_field_nodes, field.count);
    VolumeTables result{upload_medium_programs(device, host),
                        check_runes(device.create_immutable_buffer<VolumeRegion>(host.region_records)),
                        check_runes(device.create_immutable_buffer<VolumeEmitter>(host.emitters)),
                        check_runes(device.create_immutable_buffer<EmissionNode>(host.emitter_nodes)), recording,
                        {}, {}, {}};
    if (!host.spectral_coefficients.empty()) {
        result.spectral_coefficients =
            check_runes(device.create_immutable_buffer<VolumeSpectralCoefficients>(host.spectral_coefficients));
        result.spectral_curves = upload_spectral_curves(device, host.spectral_curves);
    }
    if (recording.spectral_spatial)
        result.spectral_diameters = check_runes(device.create_immutable_buffer<float>(host.spectral_diameters));
    return result;
}
VolumeTables upload_volume_tables(const runes::Device &device, HostVolumeTables tables) {
    return upload_volume_tables(device, ValidatedHostVolumeTables(std::move(tables)));
}
} // namespace sowilo
