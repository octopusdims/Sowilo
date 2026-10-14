#pragma once
#include "core/runes.hpp"
#include "core/dsl_math.hpp"
#include "volume/bounds.hpp"
#include <array>
#include <cstdint>
#include <source_location>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace sowilo {
namespace volume_table {
enum class MaterialFieldRole : unsigned { Extinction, Albedo, G1, G2, Weight };
// Logical active-set and phase-region limit. Private storage may use a smaller bucket.
inline constexpr unsigned logical_region_limit = 64;
inline constexpr unsigned logical_lobe_limit = logical_region_limit * 2u;
}
// Immutable upload metadata used only by C++ kernel recording. Defaults retain
// every path for manually assembled resource sets. An uploaded summary can
// remove only capabilities absent from the validated, final packed tables.
struct VolumeRecordingCapabilities {
    std::uint32_t region_flags = ~0u, field_opcode_mask = ~0u;
    // Largest node count in every validated packed field, including fields
    // unused by current materials/regions. Manual resource sets keep64.
    std::uint32_t max_field_nodes = 64u;
    // Complete final region table cardinality, including independent sources.
    // Manual resource sets keep the original logical-region allocation.
    std::uint32_t region_count = volume_table::logical_region_limit;
    // Manual tables retain both cached and complete overflow traversal.
    // A validated complete upload alone certifies at most 64 unique regions.
    // Phase keeps the same 64-region / 128-lobe logical thresholds.
    bool may_overflow_region_cache = true;
    // False only when every heterogeneous region's complete control-cell table
    // proves zero RGB extinction upper bounds. Sources and scattering fields
    // may still vary; manual/unknown tables retain the original estimator graph.
    bool may_have_positive_heterogeneous_extinction = true;
    bool nonconstant_fields = true;
    // Legacy regions use single HG; this summary covers every packed material.
    bool dual_hg = true;
    bool rayleigh = true;
    std::array<bool, 5> nonconstant_material_fields{true, true, true, true, true};
    bool may_have_region(unsigned mask) const { return (region_flags & mask) != 0u; }
    bool may_have_field_opcode(unsigned opcode) const { return (field_opcode_mask & (1u << opcode)) != 0u; }
    bool may_have_nonconstant_material_field(volume_table::MaterialFieldRole role) const {
        return nonconstant_material_fields[static_cast<unsigned>(role)];
    }
};
// One fixed resource set, regardless of scene instance/field/asset count. All
// offsets below address uint4/float4 rows; NanoVDB addresses alone use bytes.
struct GpuVolumeTables {
    runes::Buffer<std::uint32_t> words;
    runes::Buffer<runes::uint4> meta;
    runes::Buffer<runes::float4> values;
    VolumeRecordingCapabilities recording;
};
namespace volume_table {
inline constexpr std::uint32_t invalid = ~0u;
inline constexpr unsigned header_rows = 3, region_meta_stride = 3, region_value_stride = 19;
inline constexpr unsigned material_meta_stride = 2, material_value_stride = 3;
inline constexpr unsigned field_node_meta_stride = 2, field_node_value_stride = 6;
inline constexpr unsigned cell_value_stride = 4, emitter_value_stride = 7;
// Region value rows. A named matrix index is the first of three rows.
inline constexpr unsigned region_support_min = 3; // xyz bounds, w = density scale
inline constexpr unsigned region_support_max = 4; // xyz bounds, w = emission proposal rate
inline constexpr unsigned region_local_to_world = 5;
inline constexpr unsigned region_control_min = 8;
inline constexpr unsigned region_control_max = 9;
inline constexpr unsigned region_sigma_a = 10;
inline constexpr unsigned region_sigma_s = 11;
inline constexpr unsigned region_emission = 12; // xyz emission, w = legacy anisotropy
inline constexpr unsigned region_local_to_temperature = 13;
inline constexpr unsigned region_temperature = 16; // scale, offset, emission scale
inline constexpr unsigned cell_extinction_upper = 0;
inline constexpr unsigned cell_extinction_lower = 1;
inline constexpr unsigned cell_extinction_mean = 2;
inline constexpr unsigned cell_residual_control = 3;
inline constexpr unsigned asset_support_min = 1;
inline constexpr unsigned asset_support_max = 2;
enum RegionFlag : std::uint32_t {
    Grid = 1u,
    Material = 2u,
    Unbounded = 4u,
    Emissive = 8u,
    Thermal = 16u,
    ExtinctionVarying = 32u,
    ScatteringVarying = 64u,
    EmissionVarying = 128u,
    TemperatureVarying = 256u,
    ScatteringSupport = 1024u,
};
enum FieldFlag : std::uint32_t { Scalar = 1u, Constant = 2u };
// Meta header 0: regions base/count, materials base/count.
//             1: assets base/count, fields base/count.
//             2: emitters base/count, blackbody value base, reserved.
// Region meta 0: flags, medium identity, material ID, density asset ID.
//             1: cell meta base/count, region value base, temperature asset ID.
//             2: emitter ID, reserved x3.
// Region values: world_to_local[0..2], support min[3](w=density scale),
// support max[4](w=emission proposal rate), local_to_world[5..7], control
// min/max[8..9], sigma_a/s[10..11], emission[12](w=legacy g),
// local_to_temperature[13..15], temperature scale/offset/emission scale[16],
// conservative world min/max[17..18]. Temperature support is the asset's
// density hierarchy support, stored in asset values rows 1/2.
// Material meta 0: extinction, albedo, g1, g2 field IDs.
//               1: weight field ID, PhaseKind, reserved, material value base.
// Material values: extinction lower/upper/midpoint.
// Asset meta: arena byte base, relative root byte, word count, value base.
// Asset values: background/range min/range max, support min/max (density only).
// Field meta: node meta base, node count, value base, FieldFlag.
// Field values: lower/upper. Node meta 0: VolumeFieldOp, input indices[3];
// node meta 1: value base, asset ID, ramp value base/count. Node values:
// lower/upper/parameters, to_index[3]. Ramp row: position/value RGB.
// Cell meta: children local index (zero=leaf), value base, reserved x2.
// Cell values: extinction upper/lower/mean (w=density max/min/mean),
// constant residual control.
// Emitter meta: node value base/count, emitter value base, region ID.
// Emitter values: unit_to_world[3], world_to_unit[3], CDFlo/hi/volume scale.
// Emitter node: CDFlo/hi/unit PDF/bitcast(local child index).
} // namespace volume_table
} // namespace sowilo

namespace sowilo::gpu::volume {
// Physical allocation buckets use the complete validated region count. The
// logical query/phase limits remain 64 regions / 128 lobes, including overflow.
inline unsigned runtime_region_storage_capacity(std::uint32_t region_count) {
    unsigned capacity = 1u;
    while (capacity < volume_table::logical_region_limit && capacity < region_count) capacity *= 2u;
    return capacity;
}
// Only the selected host alternative constructs a Runes Array. Monostate
// prevents a default alternative from recording an extra private allocation.
// std::visit dispatches while recording, never in the generated GPU program.
template <typename T> class RuntimePrivateArray {
    using Storage = std::variant<std::monostate, Array<T, 1>, Array<T, 2>, Array<T, 4>, Array<T, 8>, Array<T, 16>,
                                 Array<T, 32>, Array<T, 64>, Array<T, 128>>;
    Storage storage_;

  public:
    explicit RuntimePrivateArray(unsigned capacity = volume_table::logical_region_limit) {
        switch (capacity) {
        case 1u:
            storage_.template emplace<Array<T, 1>>();
            break;
        case 2u:
            storage_.template emplace<Array<T, 2>>();
            break;
        case 4u:
            storage_.template emplace<Array<T, 4>>();
            break;
        case 8u:
            storage_.template emplace<Array<T, 8>>();
            break;
        case 16u:
            storage_.template emplace<Array<T, 16>>();
            break;
        case 32u:
            storage_.template emplace<Array<T, 32>>();
            break;
        case 64u:
            storage_.template emplace<Array<T, 64>>();
            break;
        case 128u:
            storage_.template emplace<Array<T, 128>>();
            break;
        default:
            throw std::invalid_argument("invalid volume private storage bucket");
        }
    }
    template <typename I>
    Value<T> read(I &&index, const std::source_location &where = std::source_location::current()) const {
        return std::visit(
            [&](const auto &array) -> Value<T> {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(array)>, std::monostate>)
                    throw std::logic_error("volume private storage is not initialized");
                else
                    return array.read(std::forward<I>(index), where);
            },
            storage_);
    }
    template <typename I, typename V>
    void write(I &&index, V &&value, const std::source_location &where = std::source_location::current()) const {
        std::visit(
            [&](const auto &array) {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(array)>, std::monostate>)
                    throw std::logic_error("volume private storage is not initialized");
                else
                    array.write(std::forward<I>(index), std::forward<V>(value), where);
            },
            storage_);
    }
};
static_assert(volume_table::logical_region_limit == 64u, "private region buckets hard-code the logical limit");
static_assert(volume_table::logical_lobe_limit == 128u, "the lobe bucket stores two closures per region");
inline Float3 table_transform(const GpuVolumeTables &tables, U row, V3 p, bool point = true) {
    const auto x = tables.values->read(row), y = tables.values->read(row + 1u), z = tables.values->read(row + 2u);
    auto dot = [&](V4 r) {
        Var<float> result =
            extract<0>(p) * extract<0>(r) + extract<1>(p) * extract<1>(r) + extract<2>(p) * extract<2>(r);
        if (point) result.store(result.load() + extract<3>(r));
        return result.load();
    };
    return make_float3(dot(x), dot(y), dot(z));
}
// This view is entirely addressed by expressions. It never contains or
// dispatches over captured host GpuVolume objects.
struct TableRegion {
    const GpuVolumeTables &tables;
    UInt id, flags, medium_id, material_id, density_asset, cells, cell_count, value_base, temperature_asset;

  private:
    struct Metadata {
        UInt4 identity, storage;
    };
    static Metadata read_metadata(const GpuVolumeTables &tables, U index) {
        const auto header = tables.meta->read(0u);
        const auto base = extract<0>(header) + index * volume_table::region_meta_stride;
        return {tables.meta->read(base), tables.meta->read(base + 1u)};
    }
    TableRegion(const GpuVolumeTables &tables, U index, const Metadata &meta)
        : tables(tables), id(index), flags(extract<0>(meta.identity)), medium_id(extract<1>(meta.identity)),
          material_id(extract<2>(meta.identity)), density_asset(extract<3>(meta.identity)),
          cells(extract<0>(meta.storage)), cell_count(extract<1>(meta.storage)), value_base(extract<2>(meta.storage)),
          temperature_asset(extract<3>(meta.storage)) {}

  public:
    // Every metadata value is read exactly once at construction. Copies retain
    // those snapshots and record no metadata loads or writable device locals.
    explicit TableRegion(const GpuVolumeTables &tables, U index)
        : TableRegion(tables, index, read_metadata(tables, index)) {}
    Bool has(unsigned mask) const { return (flags & mask) != 0u; }
    Float4 value(unsigned row) const { return tables.values->read(value_base + row); }
    Float3 to_local(V3 p, bool point = true) const { return table_transform(tables, value_base, p, point); }
    Float3 to_world(V3 p, bool point = true) const {
        return table_transform(tables, value_base + volume_table::region_local_to_world, p, point);
    }
    Float4 support_min() const { return value(volume_table::region_support_min); }
    Float4 support_max() const { return value(volume_table::region_support_max); }
    Float4 control_min() const { return value(volume_table::region_control_min); }
    Float4 control_max() const { return value(volume_table::region_control_max); }
    Float4 sigma_a() const { return value(volume_table::region_sigma_a); }
    Float4 sigma_s() const { return value(volume_table::region_sigma_s); }
    Float4 emission() const { return value(volume_table::region_emission); }
    Float4 temperature_properties() const { return value(volume_table::region_temperature); }
    Float3 to_temperature(V3 p, bool point = true) const {
        return table_transform(tables, value_base + volume_table::region_local_to_temperature, p, point);
    }
    UInt4 material(unsigned row = 0) const {
        const auto header = tables.meta->read(0u);
        return tables.meta->read(extract<2>(header) + material_id * volume_table::material_meta_stride + row);
    }
    UInt4 cell(U index) const { return tables.meta->read(cells + index); }
    Float4 cell_value(U index, unsigned row) const { return tables.values->read(extract<1>(cell(index)) + row); }
    Float3 extinction_proxy() const {
        Var<runes::float3> result = xyz(sigma_a()) + xyz(sigma_s());
        if (tables.recording.may_have_region(volume_table::Material))
            if_(has(volume_table::Material),
                [&] { result.store(xyz(tables.values->read(extract<3>(material(1)) + 2u))); });
        return result.load();
    }
    Float3 extinction_upper() const { return xyz(cell_value(UInt{0u}, volume_table::cell_extinction_upper)); }
    Float3 extinction_lower() const { return xyz(cell_value(UInt{0u}, volume_table::cell_extinction_lower)); }
    Bool extinction_constant() const { return !has(volume_table::Grid | volume_table::ExtinctionVarying); }
    Bool scattering_constant() const {
        return !has(volume_table::Grid | volume_table::ExtinctionVarying | volume_table::ScatteringVarying);
    }
    Bool emission_constant() const { return !has(volume_table::Grid | volume_table::EmissionVarying); }
};
inline UInt4 table_asset(const GpuVolumeTables &tables, U id) {
    return tables.meta->read(extract<0>(tables.meta->read(1u)) + id);
}
inline UInt4 table_field(const GpuVolumeTables &tables, U id) {
    return tables.meta->read(extract<2>(tables.meta->read(1u)) + id);
}
} // namespace sowilo::gpu::volume
