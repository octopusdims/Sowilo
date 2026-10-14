#pragma once
#include "volume/runtime_field.hpp"
#include "volume/blackbody.hpp"
#include "volume/phase_descriptor.hpp"

namespace sowilo::gpu::volume {
struct RuntimeCoefficients {
    Var<runes::float3> extinction = runes::float3{}, scattering = runes::float3{};
    Var<runes::float3> absorption = runes::float3{}, emission = runes::float3{};
};
inline Bool table_contains(V3 lower, V3 upper, V3 point) {
    return (extract<0>(point) >= extract<0>(lower)) & (extract<0>(point) <= extract<0>(upper)) &
           (extract<1>(point) >= extract<1>(lower)) & (extract<1>(point) <= extract<1>(upper)) &
           (extract<2>(point) >= extract<2>(lower)) & (extract<2>(point) <= extract<2>(upper));
}
inline Float3 runtime_absorption(const TableRegion &region, V3 local, F density) {
    Var<runes::float3> result = scale(xyz(region.sigma_a()), density);
    if (region.tables.recording.may_have_region(volume_table::Material))
        if_(region.has(volume_table::Material), [&] {
            result.store(
                runtime_extinction(region, local, density) *
                (splat(Float{1.f}) - runtime_material_field_value(region.tables, extract<1>(region.material()), local,
                                                                  volume_table::MaterialFieldRole::Albedo)));
        });
    return result.load();
}
inline Float3 runtime_emission_from_absorption(const TableRegion &region, V3 local, F density, V3 absorption) {
    Var<runes::float3> result = scale(xyz(region.emission()), density);
    if (!region.tables.recording.may_have_region(volume_table::Thermal)) return result.load();
    if_(region.has(volume_table::Thermal), [&] {
        const auto asset = table_asset(region.tables, region.temperature_asset);
        const auto support = extract<3>(asset);
        const auto point = region.to_temperature(local);
        Var<float> temperature = 0.f;
        if_(region.has(volume_table::TemperatureVarying) & runtime_nano_index_safe(point) &
                table_contains(xyz(region.tables.values->read(support + volume_table::asset_support_min)),
                               xyz(region.tables.values->read(support + volume_table::asset_support_max)), point),
            [&] {
                ArenaNanoAccessor reader(region.tables.words, extract<0>(asset), extract<1>(asset));
                temperature.store(reader.trilinear(point));
            });
        const auto properties = region.temperature_properties();
        const auto kelvin = (temperature.load() - extract<1>(properties)) * extract<0>(properties);
        if_(kelvin > float(minimum_blackbody_temperature), [&] {
            const auto coordinate =
                clamp(kelvin * volume_table::blackbody_lut_scale, 0.f, volume_table::blackbody_lut_last);
            const auto index = cast<std::uint32_t>(minimum(coordinate, volume_table::blackbody_lut_last - 1.f));
            const auto fraction = coordinate - cast<float>(index);
            const auto base = extract<2>(region.tables.meta->read(2u));
            const auto color = scale(xyz(region.tables.values->read(base + index)), 1.f - fraction) +
                               scale(xyz(region.tables.values->read(base + index + 1u)), fraction);
            auto material_source = [&] {
                result.store(result.load() + (scale(absorption * color, extract<2>(properties))));
            };
            auto legacy_source = [&] {
                result.store(result.load() + (scale(xyz(region.sigma_a()) * color, density * extract<2>(properties))));
            };
            if (region.tables.recording.may_have_region(volume_table::Material))
                if_else(region.has(volume_table::Material), material_source, legacy_source);
            else
                legacy_source();
        });
    });
    return result.load();
}
inline RuntimeCoefficients runtime_coefficients(const TableRegion &region, V3 local, F density, bool emission = true) {
    RuntimeCoefficients result;
    result.extinction.store(runtime_extinction(region, local, density));
    result.scattering.store(scale(xyz(region.sigma_s()), density));
    result.absorption.store(scale(xyz(region.sigma_a()), density));
    if (region.tables.recording.may_have_region(volume_table::Material))
        if_(region.has(volume_table::Material), [&] {
            const auto albedo = runtime_material_field_value(region.tables, extract<1>(region.material()), local,
                                                             volume_table::MaterialFieldRole::Albedo);
            result.scattering.store(result.extinction.load() * albedo);
            result.absorption.store(result.extinction.load() * (splat(Float{1.f}) - albedo));
        });
    if (emission)
        if_(region.has(volume_table::Emissive), [&] {
            result.emission.store(runtime_emission_from_absorption(region, local, density, result.absorption.load()));
        });
    return result;
}
struct RuntimePhase {
    UInt kind;
    Float g1, g2, weight;
};
inline RuntimePhase runtime_phase(const TableRegion &region, V3 local) {
    Var<std::uint32_t> kind = unsigned(PhaseKind::Hg);
    Var<float> g1 = extract<3>(region.emission()), g2 = 0.f, weight = 1.f;
    if (!region.tables.recording.may_have_region(volume_table::Material))
        return {kind.load(), g1.load(), g2.load(), weight.load()};
    if_(region.has(volume_table::Material), [&] {
        const auto a = region.material(), b = region.material(1);
        kind.store(extract<1>(b));
        auto read_hg = [&] {
            g1.store(runtime_material_field_scalar(region.tables, extract<2>(a), local,
                                                   volume_table::MaterialFieldRole::G1));
        };
        if (region.tables.recording.rayleigh)
            if_(kind.load() != unsigned(PhaseKind::Rayleigh), read_hg);
        else
            read_hg();
        if (region.tables.recording.dual_hg) {
            if_(kind.load() == unsigned(PhaseKind::DualHg), [&] {
                g2.store(runtime_material_field_scalar(region.tables, extract<3>(a), local,
                                                       volume_table::MaterialFieldRole::G2));
                weight.store(runtime_material_field_scalar(region.tables, extract<0>(b), local,
                                                           volume_table::MaterialFieldRole::Weight));
            });
        }
    });
    return {kind.load(), g1.load(), g2.load(), weight.load()};
}
} // namespace sowilo::gpu::volume
