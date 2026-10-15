#pragma once
#include "scene/gpu_volume_tables.hpp"
#include "scene/aggregate.hpp"
#include "scene/placed_volume.hpp"
#include "scene/render_settings.hpp"
#include <span>
#include <utility>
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
// Owns the host tables that passed validation. Callers keep a separate mutable
// table when they want to construct an illegal case.
class ValidatedHostVolumeTables {
    HostVolumeTables tables_;

  public:
    explicit ValidatedHostVolumeTables(HostVolumeTables tables) : tables_(std::move(tables)) {
        validate_volume_tables(tables_);
    }
    [[nodiscard]] const HostVolumeTables &tables() const { return tables_; }
};
[[nodiscard]] GpuVolumeTables upload_volume_tables(const runes::Device &, const ValidatedHostVolumeTables &);
[[nodiscard]] GpuVolumeTables upload_volume_tables(const runes::Device &, HostVolumeTables);
} // namespace sowilo
