#pragma once
#include "volume/runtime_field.hpp"

namespace sowilo::gpu::volume {
struct RuntimeCoefficients {
    Float3 extinction = runes::float3{}, scattering = runes::float3{};
    Float3 absorption = runes::float3{}, emission = runes::float3{};
};
inline Bool table_contains(V3 lower, V3 upper, V3 point) {
    return (extract<0>(point)>=extract<0>(lower)) & (extract<0>(point)<=extract<0>(upper)) &
           (extract<1>(point)>=extract<1>(lower)) & (extract<1>(point)<=extract<1>(upper)) &
           (extract<2>(point)>=extract<2>(lower)) & (extract<2>(point)<=extract<2>(upper));
}
inline Float3 runtime_absorption(const TableRegion &region, V3 local, F density) {
    Float3 result = scale(xyz(region.value(10)), density);
    if (region.tables.recording.may_have_region(volume_table::Material)) if_(region.has(volume_table::Material), [&] {
        result = runtime_extinction(region, local, density) *
                 (splat(Float{1.f}) - runtime_material_field_value(region.tables, extract<1>(region.material()), local,
                                                                  volume_table::MaterialFieldRole::Albedo));
    });
    return result;
}
inline Float3 runtime_emission_from_absorption(const TableRegion &region, V3 local, F density, V3 absorption) {
    Float3 result = scale(xyz(region.value(12)), density);
    if (!region.tables.recording.may_have_region(volume_table::Thermal)) return result;
    if_(region.has(volume_table::Thermal), [&] {
        const auto asset = table_asset(region.tables, region.temperature_asset);
        const auto support = extract<3>(asset);
        const auto point = table_transform(region.tables, region.value_base + 13u, local);
        Float temperature = 0.f;
        if_(region.has(volume_table::TemperatureVarying) & runtime_nano_index_safe(point) &
            table_contains(xyz(region.tables.values->read(support+1u)), xyz(region.tables.values->read(support+2u)), point), [&] {
                ArenaNanoAccessor reader(region.tables.words, extract<0>(asset), extract<1>(asset));
                temperature = reader.trilinear(point);
            });
        const auto properties = region.value(16);
        const auto kelvin = (temperature-extract<1>(properties))*extract<0>(properties);
        if_(kelvin>100.f, [&] {
            const auto coordinate = clamp(kelvin*(8192.f/50000.f),0.f,8192.f);
            const auto index = cast<std::uint32_t>(minimum(coordinate,8191.f));
            const auto fraction = coordinate-cast<float>(index);
            const auto base = extract<2>(region.tables.meta->read(2u));
            const auto color = scale(xyz(region.tables.values->read(base+index)),1.f-fraction)+
                               scale(xyz(region.tables.values->read(base+index+1u)),fraction);
            auto material_source = [&] {
                result += scale(absorption*color,extract<2>(properties));
            };
            auto legacy_source = [&] {
                result += scale(xyz(region.value(10))*color,density*extract<2>(properties));
            };
            if (region.tables.recording.may_have_region(volume_table::Material))
                if_else(region.has(volume_table::Material), material_source, legacy_source);
            else legacy_source();
        });
    });
    return result;
}
inline RuntimeCoefficients runtime_coefficients(const TableRegion &region, V3 local, F density, bool emission = true) {
    RuntimeCoefficients result;
    result.extinction = runtime_extinction(region,local,density);
    result.scattering = scale(xyz(region.value(11)),density);
    result.absorption = scale(xyz(region.value(10)),density);
    if (region.tables.recording.may_have_region(volume_table::Material)) if_(region.has(volume_table::Material), [&] {
        const auto albedo = runtime_material_field_value(region.tables,extract<1>(region.material()),local,
                                                        volume_table::MaterialFieldRole::Albedo);
        result.scattering = result.extinction*albedo;
        result.absorption = result.extinction*(splat(Float{1.f})-albedo);
    });
    if(emission) if_(region.has(volume_table::Emissive), [&] {
        result.emission = runtime_emission_from_absorption(region,local,density,result.absorption);
    });
    return result;
}
struct RuntimePhase {
    Float g1=0.f,g2=0.f,weight=1.f;
    Bool dual=false;
};
inline RuntimePhase runtime_phase(const TableRegion &region,V3 local) {
    RuntimePhase result;
    result.g1=extract<3>(region.value(12));
    if (!region.tables.recording.may_have_region(volume_table::Material)) return result;
    if_(region.has(volume_table::Material), [&] {
        const auto a=region.material(),b=region.material(1);
        result.g1=runtime_material_field_scalar(region.tables,extract<2>(a),local,volume_table::MaterialFieldRole::G1);
        if (region.tables.recording.dual_hg) {
            result.dual=extract<1>(b)==1u; // PhaseKind::DualHg, table ABI.
            if_(result.dual, [&] {
                result.g2=runtime_material_field_scalar(region.tables,extract<3>(a),local,volume_table::MaterialFieldRole::G2);
                result.weight=runtime_material_field_scalar(region.tables,extract<0>(b),local,volume_table::MaterialFieldRole::Weight);
            });
        }
    });
    return result;
}
} // namespace sowilo::gpu::volume
