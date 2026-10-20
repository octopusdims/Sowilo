#pragma once
#include "scene/volume_tables.hpp"
#include "scene/aggregate.hpp"
#include "scene/placed_volume.hpp"
#include "medium/control_settings.hpp"
#include <span>

namespace sowilo {
class StartupMetrics;
// Renderer resource set: scene counts affect uploaded rows, never the number
// of captured buffers or the shape of the recorded volume traversal.
struct RuntimeVolumes {
    VolumeTables tables;
    VolumeAggregateResources aggregate, emitter_aggregate;
    std::uint32_t region_count{}, emitter_count{};
    bool scattering{}, emissive{}, heterogeneous{};
    std::uint64_t asset_bytes{}, field_bytes{}, cell_bytes{}, emitter_bytes{};
    std::uint64_t table_bytes{}, device_bytes{};
};
[[nodiscard]] RuntimeVolumes upload_runtime_volumes(const runes::Device &, std::span<const Medium>,
                                                    std::span<const Volume>, VolumeControlSettings = {},
                                                    StartupMetrics * = nullptr);
} // namespace sowilo
