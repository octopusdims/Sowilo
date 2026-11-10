#pragma once
#include "core/table_encoding.hpp"
#include "scene/volume_tables.hpp"
#include "scene/aggregate.hpp"
#include "scene/placed_volume.hpp"
#include "scene/render_settings.hpp"
#include <span>
#include <utility>
#include <vector>

namespace sowilo {
struct HostVolumeTables : HostMediumTables {
    std::vector<VolumeRegion> region_records;
    std::vector<VolumeEmitter> emitters;
    std::vector<EmissionNode> emitter_nodes;
    std::vector<AggregateRegion> regions;
    std::vector<AggregateRegion> emitter_regions; // Finite proposals, dense emitter IDs.
    std::vector<VolumeSpectralCoefficients> spectral_coefficients;
    std::vector<runes::float2> spectral_curves;
    std::vector<float> spectral_diameters;
    bool spectral_spatial = false;
    std::uint64_t asset_bytes{}, field_bytes{}, cell_bytes{}, emitter_bytes{};
};
// Packs and validates host data without allocating any device resources. Tables
// own all their storage and no longer depend on host field/medium lifetimes.
[[nodiscard]] HostVolumeTables pack_volume_tables(std::span<const Medium>, std::span<const Volume>,
                                                  ColorMode = ColorMode::Rgb);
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
[[nodiscard]] VolumeTables upload_volume_tables(const runes::Device &, const ValidatedHostVolumeTables &);
[[nodiscard]] VolumeTables upload_volume_tables(const runes::Device &, HostVolumeTables);
} // namespace sowilo
