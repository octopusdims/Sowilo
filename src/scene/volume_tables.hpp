#pragma once
#include "medium/data_view.hpp"
#include "scene/region_record.hpp"
#include "light/emitter_record.hpp"

namespace sowilo {
struct VolumeRecordingCapabilities : MediumRecordingCapabilities {
    std::uint32_t region_count = volume_table::logical_region_limit;
    bool may_overflow_region_cache = true;
    bool spectral_spatial = false;
    bool spectral_thermal = false;
};
struct VolumeSpectralCoefficients {
    // Each pair holds the offset and count in the optional knot buffer.
    runes::uint2 sigma_a, sigma_s, emission, extinction, albedo;
};
} // namespace sowilo
RUNES_STRUCT(sowilo::VolumeSpectralCoefficients, sigma_a, sigma_s, emission, extinction, albedo);
namespace sowilo {
struct VolumeTables {
    MediumProgramResources programs;
    runes::ImmutableBuffer<VolumeRegion> regions;
    runes::ImmutableBuffer<VolumeEmitter> emitters;
    runes::ImmutableBuffer<EmissionNode> emitter_nodes;
    VolumeRecordingCapabilities recording;
    runes::ImmutableBuffer<VolumeSpectralCoefficients> spectral_coefficients;
    runes::ImmutableBuffer<runes::float2> spectral_curves;
    runes::ImmutableBuffer<float> spectral_diameters;
    operator FieldTableView() const { return {programs.fields, recording}; }
    operator MediumTableView() const { return {programs, recording}; }
    std::uint64_t size_bytes() const {
        const auto bytes = [](const auto &buffer) { return buffer.state() ? buffer.state()->size_bytes() : 0u; };
        const auto &f = programs.fields;
        return bytes(f.words) + bytes(f.assets) + bytes(f.fields) + bytes(f.instructions) + bytes(f.ramps) +
               bytes(programs.materials) + bytes(programs.cells) + bytes(programs.blackbody) + bytes(regions) +
               bytes(emitters) + bytes(emitter_nodes) + bytes(spectral_coefficients) + bytes(spectral_curves) +
               bytes(spectral_diameters);
    }
};
} // namespace sowilo
namespace sowilo::dsl::volume {
struct TableRegion : MediumDataView {
    UInt id;
    Value<VolumeRegion> record;

  private:
    TableRegion(const VolumeTables &tables, UInt index, Value<VolumeRegion> value)
        : MediumDataView{tables, value.medium}, id(index), record(value) {}

  public:
    explicit TableRegion(const VolumeTables &tables, UInt index)
        : TableRegion(tables, index, tables.regions->read(index)) {}
    Float3 to_local(Float3 p, bool point = true) const { return table_transform(record.world_to_local, p, point); }
    Float3 to_world(Float3 p, bool point = true) const { return table_transform(record.local_to_world, p, point); }
};
} // namespace sowilo::dsl::volume
