#pragma once
#include "core/shader.hpp"
#include "medium/density_runtime.hpp"
#include "medium/blackbody.hpp"
#include "phasefunction/distribution.hpp"

namespace sowilo::dsl::volume {
struct RuntimeCoefficients {
    Var<runes::float3> extinction = runes::float3{}, scattering = runes::float3{};
    Var<runes::float3> absorption = runes::float3{}, emission = runes::float3{};
};
inline Float3 runtime_absorption(const MediumDataView &region, Float3 local, Float density) {
    Var result = region.medium.sigma_a * density;
    $if (region.has(volume_table::Material)) {
        result = runtime_extinction(region, local, density) *
                 (Float{1.f} - runtime_material_field_value(region.tables, region.material().albedo, local));
    };
    return result;
}
inline Float runtime_temperature_kelvin(const MediumDataView &region, Float3 local, bool clamp_verified_range = false) {
    const auto asset = table_asset(region.tables, region.medium.temperature_asset);
    const auto point = region.to_temperature(local);
    Var temperature = 0.f;
    $if (all(region.has(volume_table::TemperatureVarying), runtime_nano_index_safe(point),
             table_contains(asset.support_lower, asset.support_upper, point))) {
        ArenaNanoAccessor reader(region.tables.programs.fields.words, asset.base_byte, asset.root_byte);
        const auto raw = reader.trilinear(point);
        temperature = clamp_verified_range ? clamp(raw, asset.minimum, asset.maximum) : raw;
    };
    return (temperature - region.medium.temperature_offset) * region.medium.temperature_scale;
}
inline Float3 runtime_emission_from_absorption(const MediumDataView &region, Float3 local, Float density,
                                               Float3 absorption) {
    Var result = region.medium.emission * density;
    $if (region.has(volume_table::Thermal)) {
        const auto kelvin = runtime_temperature_kelvin(region, local);
        const auto properties = region.medium;
        $if (kelvin > float(minimum_blackbody_temperature)) {
            const auto coordinate =
                clamp(kelvin * volume_table::blackbody_lut_scale, 0.f, volume_table::blackbody_lut_last);
            const auto index = cast<std::uint32_t>(minimum(coordinate, volume_table::blackbody_lut_last - 1.f));
            const auto fraction = coordinate - cast<float>(index);
            const auto color = region.tables.programs.blackbody->read(index) * (1.f - fraction) +
                               region.tables.programs.blackbody->read(index + 1u) * fraction;
            auto material_source = [&] { result += absorption * color * properties.emission_scale; };
            auto legacy_source = [&] {
                result += region.medium.sigma_a * color * (density * properties.emission_scale);
            };
            $if (region.has(volume_table::Material)) {
                material_source();
            } $else {
                legacy_source();
            };
        };
    };
    return result;
}
inline RuntimeCoefficients runtime_coefficients(const MediumDataView &region, Float3 local, Float density,
                                                bool emission = true) {
    RuntimeCoefficients result;
    result.extinction = runtime_extinction(region, local, density);
    result.scattering = region.medium.sigma_s * density;
    result.absorption = region.medium.sigma_a * density;
    $if (region.has(volume_table::Material)) {
        const auto albedo = runtime_material_field_value(region.tables, region.material().albedo, local);
        result.scattering = result.extinction * albedo;
        result.absorption = result.extinction * (Float{1.f} - albedo);
    };
    if (emission)
        $if (region.has(volume_table::Emissive)) {
            result.emission = runtime_emission_from_absorption(region, local, density, result.absorption);
        };
    return result;
}
inline PhaseParameters runtime_phase(const MediumDataView &region, Float3 local, bool constant_fields = false) {
    Var kind = unsigned(PhaseKind::Hg);
    Var g1 = region.medium.anisotropy, g2 = 0.f, weight = 1.f;
    $if (region.has(volume_table::Material)) {
        const auto material = region.material();
        kind = material.phase;
        const auto read = [&](UInt field) -> Float {
            if (constant_fields) return table_field(region.tables, field).lower.x;
            return runtime_material_field_scalar(region.tables, field, local);
        };
        auto read_hg = [&] { g1 = read(material.g1); };
        $if (kind != unsigned(PhaseKind::Rayleigh)) {
            read_hg();
        };
        $if (kind == unsigned(PhaseKind::DualHg)) {
            g2 = read(material.g2);
            weight = read(material.weight);
        };
    };
    return {kind, g1, g2, weight};
}
} // namespace sowilo::dsl::volume
