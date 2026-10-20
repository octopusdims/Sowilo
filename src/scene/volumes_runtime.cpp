#include "scene/volumes_runtime.hpp"
#include "scene/volume_arena.hpp"
#include "core/startup_metrics.hpp"
#include <limits>

namespace sowilo {
RuntimeVolumes upload_runtime_volumes(const runes::Device &device, std::span<const Medium> media,
                                      std::span<const Volume> regions, VolumeControlSettings control,
                                      StartupMetrics *metrics) {
    if (media.size() >= std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("volume medium identities exceed uint32 capacity");
    StartupTimer timer{metrics, "volume_tables_prepare"};
    auto packed = pack_volume_tables(media, regions, control);
    const ValidatedHostVolumeTables validated(std::move(packed));
    const auto &host = validated.tables();
    const auto aggregate = make_volume_aggregate(host.regions, static_cast<std::uint32_t>(media.size()));
    const auto emitters = make_volume_aggregate(host.emitter_regions, 0u);
    RuntimeVolumes result;
    result.region_count = host.meta[0][1];
    result.emitter_count = host.meta[2][1];
    for (std::uint32_t i = 0; i < result.region_count; ++i) {
        const auto flags = host.meta[host.meta[0][0] + i * volume_table::region_meta_stride][0];
        result.scattering |= (flags & volume_table::ScatteringSupport) != 0;
        result.emissive |= (flags & volume_table::Emissive) != 0;
        result.heterogeneous |= (flags & (volume_table::Grid | volume_table::ExtinctionVarying)) != 0;
    }
    result.asset_bytes = host.asset_bytes;
    result.field_bytes = host.field_bytes;
    result.cell_bytes = host.cell_bytes;
    result.emitter_bytes = host.emitter_bytes;
    result.table_bytes = host.words.size() * sizeof(std::uint32_t) + host.meta.size() * sizeof(runes::uint4) +
                         host.values.size() * sizeof(runes::float4);
    result.tables = upload_volume_tables(device, validated);
    result.aggregate = upload_volume_aggregate(device, aggregate);
    result.emitter_aggregate = upload_volume_aggregate(device, emitters);
    result.device_bytes = result.table_bytes + result.aggregate.bytes + result.emitter_aggregate.bytes;
    if (metrics) {
        metrics->count("volume_regions", result.region_count);
        metrics->count("volume_emitters", result.emitter_count);
        metrics->count("volume_asset_bytes", result.asset_bytes);
        metrics->count("volume_field_program_bytes", result.field_bytes);
        metrics->count("volume_cell_bytes", result.cell_bytes);
        metrics->count("volume_emitter_bytes", result.emitter_bytes);
        metrics->count("volume_table_bytes", result.table_bytes);
        metrics->count("volume_aggregate_bytes", result.aggregate.bytes);
        metrics->count("volume_emitter_aggregate_bytes", result.emitter_aggregate.bytes);
        metrics->count("volume_device_bytes", result.device_bytes);
        metrics->count("volume_resource_count", 7u);
        metrics->peak("volume_aggregate_depth", aggregate.maximum_depth);
    }
    return result;
}
} // namespace sowilo
