#pragma once
#include "medium/density_runtime.hpp"
#include "medium/blackbody.hpp"
#include "phasefunction/distribution.hpp"

namespace sowilo::dsl::volume {
struct RuntimeCoefficients {
    Var<runes::float3> extinction = runes::float3{}, scattering = runes::float3{};
    Var<runes::float3> absorption = runes::float3{}, emission = runes::float3{};
};
inline Float3 runtime_absorption(const MediumDataView &region, V3 local, F density) {
    Var<runes::float3> result = scale(region.medium.sigma_a, density);
    if_(region.has(volume_table::Material), [&] {
        result.store(
            runtime_extinction(region, local, density) *
            (splat(Float{1.f}) - runtime_material_field_value(region.tables, region.material().albedo, local)));
    });
    return result.load();
}
inline Float runtime_temperature_kelvin(const MediumDataView &region, V3 local, bool clamp_verified_range = false) {
    const auto asset = table_asset(region.tables, region.medium.temperature_asset);
    const auto point = region.to_temperature(local);
    Var<float> temperature = 0.f;
    if_(region.has(volume_table::TemperatureVarying) & runtime_nano_index_safe(point) &
            table_contains(asset.support_lower, asset.support_upper, point),
        [&] {
            ArenaNanoAccessor reader(region.tables.programs.fields.words, asset.base_byte, asset.root_byte);
            const auto raw = reader.trilinear(point);
            temperature.store(clamp_verified_range ? clamp(raw, asset.minimum, asset.maximum) : raw);
        });
    return (temperature.load() - region.medium.temperature_offset) * region.medium.temperature_scale;
}
inline Float3 runtime_emission_from_absorption(const MediumDataView &region, V3 local, F density, V3 absorption) {
    Var<runes::float3> result = scale(region.medium.emission, density);
    if_(region.has(volume_table::Thermal), [&] {
        const auto kelvin = runtime_temperature_kelvin(region, local);
        const auto properties = region.medium;
        if_(kelvin > float(minimum_blackbody_temperature), [&] {
            const auto coordinate =
                clamp(kelvin * volume_table::blackbody_lut_scale, 0.f, volume_table::blackbody_lut_last);
            const auto index = cast<std::uint32_t>(minimum(coordinate, volume_table::blackbody_lut_last - 1.f));
            const auto fraction = coordinate - cast<float>(index);
            const auto color = scale(region.tables.programs.blackbody->read(index), 1.f - fraction) +
                               scale(region.tables.programs.blackbody->read(index + 1u), fraction);
            auto material_source = [&] {
                result.store(result.load() + (scale(absorption * color, properties.emission_scale)));
            };
            auto legacy_source = [&] {
                result.store(result.load() +
                             (scale(region.medium.sigma_a * color, density * properties.emission_scale)));
            };
            if_else(region.has(volume_table::Material), material_source, legacy_source);
        });
    });
    return result.load();
}
inline RuntimeCoefficients runtime_coefficients(const MediumDataView &region, V3 local, F density,
                                                bool emission = true) {
    RuntimeCoefficients result;
    result.extinction.store(runtime_extinction(region, local, density));
    result.scattering.store(scale(region.medium.sigma_s, density));
    result.absorption.store(scale(region.medium.sigma_a, density));
    if_(region.has(volume_table::Material), [&] {
        const auto albedo = runtime_material_field_value(region.tables, region.material().albedo, local);
        result.scattering.store(result.extinction.load() * albedo);
        result.absorption.store(result.extinction.load() * (splat(Float{1.f}) - albedo));
    });
    if (emission)
        if_(region.has(volume_table::Emissive), [&] {
            result.emission.store(runtime_emission_from_absorption(region, local, density, result.absorption.load()));
        });
    return result;
}
inline PhaseParameters runtime_phase(const MediumDataView &region, V3 local, bool constant_fields = false) {
    Var<std::uint32_t> kind = unsigned(PhaseKind::Hg);
    Var<float> g1 = region.medium.anisotropy, g2 = 0.f, weight = 1.f;
    if_(region.has(volume_table::Material), [&] {
        const auto material = region.material();
        kind.store(material.phase);
        const auto read = [&](U field) -> Float {
            if (constant_fields) return extract<0>(table_field(region.tables, field).lower);
            return runtime_material_field_scalar(region.tables, field, local);
        };
        auto read_hg = [&] { g1.store(read(material.g1)); };
        if_(kind.load() != unsigned(PhaseKind::Rayleigh), read_hg);
        if_(kind.load() == unsigned(PhaseKind::DualHg), [&] {
            g2.store(read(material.g2));
            weight.store(read(material.weight));
        });
    });
    return {kind.load(), g1.load(), g2.load(), weight.load()};
}
} // namespace sowilo::dsl::volume
