#pragma once
#include "core/runes.hpp"
#include "reference/volumes.hpp"
#include "medium/blackbody.hpp"
#include "scene/query/ray_query_types.hpp"
#include "reference/nano_reader.hpp"
#include <memory>

namespace sowilo::dsl::volume {
inline Float3 transformed(const Mat4 &m, Float3 p, bool point) {
    auto row = [&](unsigned r) {
        Var<float> v = extract<0>(p) * m(r, 0) + extract<1>(p) * m(r, 1) + extract<2>(p) * m(r, 2);
        if (point) v.store(v.load() + m(r, 3));
        return v.load();
    };
    return make_float3(row(0), row(1), row(2));
}
// Point queries include both faces; ray traversal separately uses [enter, exit).
inline Bool contains(const VolumeBounds &b, Float3 p) {
    return (extract<0>(p) >= b.min[0]) & (extract<0>(p) <= b.max[0]) & (extract<1>(p) >= b.min[1]) &
           (extract<1>(p) <= b.max[1]) & (extract<2>(p) >= b.min[2]) & (extract<2>(p) <= b.max[2]);
}

// The caller decides whether the point is inside the region. Ray queries pass
// their persistent cache; event-local phase queries create a short-lived reader.
inline Float density_at(const ReferenceVolume &region, Float3 local, NanoAccessor *cached = nullptr) {
    if (!region.grid) return Float{1.f};
    if (cached) return cached->trilinear(local) * region.density_scale;
    NanoAccessor reader(region.density, region.root_byte);
    return reader.trilinear(local) * region.density_scale;
}
inline Float3 extinction_at(const ReferenceVolume &region, Float density) {
    if (region.extinction_varying) throw std::invalid_argument("spatial extinction requires a local point query");
    return scale(Float3{(volume_extinction(region))}, density);
}
inline Float3 extinction_at(const ReferenceVolume &region, Float3 local, Float density) {
    if (!region.extinction_varying) return extinction_at(region, density);
    return scale(field_value(region.extinction_field, local), density);
}
inline Float3 albedo_at(const ReferenceVolume &region, Float3 local) {
    return region.albedo.constant ? Float3{(region.albedo.constant_value)} : field_value(region.albedo, local);
}
inline Float3 scattering_at(const ReferenceVolume &region, Float3 local, Float density) {
    if (!region.material) return scale(Float3{(region.sigma_s)}, density);
    return extinction_at(region, local, density) * albedo_at(region, local);
}
inline Float3 absorption_at(const ReferenceVolume &region, Float3 local, Float density) {
    if (!region.material) return scale(Float3{(region.sigma_a)}, density);
    const auto extinction = extinction_at(region, local, density);
    return extinction * (splat(Float{1.f}) - albedo_at(region, local));
}
inline Float anisotropy_at(const ReferenceVolume &region, Float3 local) {
    if (!region.material) return Float{region.g};
    if (region.anisotropy.constant) return Float{region.anisotropy.constant_value[0]};
    return field_scalar(region.anisotropy, local);
}
// Shared by traversal and event-local phase queries. Directions are transformed
// without normalization, so t stays in world metres and support is [enter,exit).
struct RayRegionGeometry {
    const ReferenceVolume *region;
    Float3 origin, direction;
    Var<float> enter = 0.f, exit;
    Var<bool> intersects = true;
    RayRegionGeometry(const ReferenceVolume &v, Float3 o, Float3 d, Float limit, UInt medium = UInt{0u})
        : region(&v), origin(transformed(v.world_to_local, o, true)),
          direction(transformed(v.world_to_local, d, false)), exit(limit) {
        if (v.medium_id) intersects.store(medium == v.medium_id);
        const float lo[]{v.bounds.min[0], v.bounds.min[1], v.bounds.min[2]},
            hi[]{v.bounds.max[0], v.bounds.max[1], v.bounds.max[2]};
        auto axis = [&](Float p, Float w, unsigned a) {
            if_else(
                w == 0.f, [&] { if_((p < lo[a]) | (p > hi[a]), [&] { intersects.store(false); }); },
                [&] {
                    const auto a0 = (lo[a] - p) / w, a1 = (hi[a] - p) / w;
                    enter.store(maximum(enter.load(), minimum(a0, a1)));
                    exit.store(minimum(exit.load(), maximum(a0, a1)));
                });
        };
        if (!v.unbounded) {
            axis(extract<0>(origin), extract<0>(direction), 0);
            axis(extract<1>(origin), extract<1>(direction), 1);
            axis(extract<2>(origin), extract<2>(direction), 2);
        }
        intersects.store(intersects.load() & (exit.load() > enter.load()));
    }
    Bool active(Float t) const { return intersects.load() & (t >= enter.load()) & (t < exit.load()); }
};
// Event-local queries retain their convenient owning interface. Persistent ray
// traversal instead shares the geometry and gives each cursor its own accessor.
struct RayDensityQuery : RayRegionGeometry {
    std::unique_ptr<NanoAccessor> reader;
    RayDensityQuery(const ReferenceVolume &v, Float3 o, Float3 d, Float limit, UInt medium = UInt{0u})
        : RayRegionGeometry(v, o, d, limit, medium) {
        if (v.grid) reader = std::make_unique<NanoAccessor>(v.density, v.root_byte);
    }
    Float density(Float t) {
        Var<float> result = 0.f;
        if_(active(t), [&] { result.store(density_at(*region, origin + scale(direction, t), reader.get())); });
        return result.load();
    }
};
inline Float3 emission_from_absorption(const ReferenceVolume &region, Float3 local, Float density, Float3 absorption) {
    Var<runes::float3> result = scale(Float3{(region.emission)}, density);
    if (region.thermal) {
        NanoAccessor temperature(region.temperature, region.temperature_root);
        const auto p = transformed(region.local_to_temperature, local, true);
        Var<float> value = 0.f;
        if (region.temperature_varying)
            if_(contains(region.temperature_bounds, p), [&] { value.store(temperature.trilinear(p)); });
        const auto kelvin = (value.load() - region.temperature_offset) * region.temperature_scale;
        if_(kelvin > float(minimum_blackbody_temperature), [&] {
            const auto coordinate =
                clamp(kelvin * volume_table::blackbody_lut_scale, 0.f, volume_table::blackbody_lut_last);
            const auto index = cast<unsigned>(minimum(coordinate, volume_table::blackbody_lut_last - 1.f));
            const auto fraction = coordinate - cast<float>(index);
            const auto rgb = scale(region.blackbody->read(index), 1.f - fraction) +
                             scale(region.blackbody->read(index + 1u), fraction);
            if (region.material)
                result.store(result.load() + scale(absorption * rgb, region.emission_scale));
            else
                result.store(result.load() + scale(Float3{(region.sigma_a)} * rgb, density * region.emission_scale));
        });
    }
    return result.load();
}
inline Float3 emission_at(const ReferenceVolume &region, Float3 local, Float density) {
    Var<runes::float3> absorption = runes::float3{};
    if (region.material && region.thermal) absorption.store(absorption_at(region, local, density));
    return emission_from_absorption(region, local, density, absorption.load());
}
// One complete material query. Scattering and thermal emission reuse the same
// albedo evaluation; phase parameters are intentionally not part of this query.
// Legacy coefficient and thermal multiplication order is retained exactly.
inline Coefficients coefficients_at(const ReferenceVolume &region, Float3 local, Float density, bool include_emission) {
    Coefficients result;
    result.extinction.store(extinction_at(region, local, density));
    if (region.material) {
        const auto albedo = albedo_at(region, local);
        result.scattering.store(result.extinction.load() * albedo);
        result.absorption.store(result.extinction.load() * (splat(Float{1.f}) - albedo));
    } else {
        result.scattering.store(scale(Float3{(region.sigma_s)}, density));
        result.absorption.store(scale(Float3{(region.sigma_a)}, density));
    }
    if (include_emission && region.emissive)
        result.emission.store(emission_from_absorption(region, local, density, result.absorption.load()));
    return result;
}
} // namespace sowilo::dsl::volume
