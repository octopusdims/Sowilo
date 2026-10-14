#pragma once
#include "volume/gpu_volume_tables.hpp"
#include "volume/aggregate.hpp"
#include "volume/medium.hpp"
#include "scene/render_settings.hpp"
#include <span>
#include <vector>

namespace sowilo {
using PackedVolumeRegion = AggregateRegion;
struct HostVolumeTables {
    std::vector<std::uint32_t> words;
    std::vector<runes::uint4> meta;
    std::vector<runes::float4> values;
    std::vector<PackedVolumeRegion> regions;
    std::vector<AggregateRegion> emitter_regions; // Finite proposals, dense emitter IDs.
    std::uint64_t asset_bytes{}, field_bytes{}, cell_bytes{}, emitter_bytes{};
};
// Packs and validates host data without allocating any GPU resources. Tables
// own all their storage and no longer depend on host field/medium lifetimes.
[[nodiscard]] HostVolumeTables pack_volume_tables(std::span<const Medium>, std::span<const Volume>,
                                                  VolumeControlSettings = {});
void validate_volume_tables(const HostVolumeTables &);
[[nodiscard]] GpuVolumeTables upload_volume_tables(const runes::Device &, const HostVolumeTables &);
} // namespace sowilo
