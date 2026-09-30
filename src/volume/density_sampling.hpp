#pragma once
#include "core/runes.hpp"
#include "volume/gpu_volumes.hpp"
#include "volume/vdb/nano_reader.hpp"
#include <memory>

namespace sowilo::gpu::volume {
inline Float3 transformed(const Mat4 &m, V3 p, bool point) {
    auto row = [&](unsigned r) {
        auto v = extract<0>(p) * m(r, 0) + extract<1>(p) * m(r, 1) + extract<2>(p) * m(r, 2);
        if (point) v = v + m(r, 3);
        return v;
    };
    return make_float3(row(0), row(1), row(2));
}
struct Coefficients {
    Float3 extinction = runes::float3{}, scattering = runes::float3{};
    Float3 emission = runes::float3{};
};
// Point queries include both faces; ray traversal separately uses [enter, exit).
inline Bool contains(const VolumeBounds &b, V3 p) {
    return (extract<0>(p) >= b.min.x) & (extract<0>(p) <= b.max.x) & (extract<1>(p) >= b.min.y) &
           (extract<1>(p) <= b.max.y) & (extract<2>(p) >= b.min.z) & (extract<2>(p) <= b.max.z);
}

// The caller decides whether the point is inside the region. Ray queries pass
// their persistent cache; event-local phase queries create a short-lived reader.
inline Float density_at(const GpuVolume &region, V3 local, NanoAccessor *cached = nullptr) {
    if (!region.grid) return Float{1.f};
    if (cached) return cached->trilinear(local) * region.density_scale;
    NanoAccessor reader(region.density, region.root_byte);
    return reader.trilinear(local) * region.density_scale;
}
// A sampled point retains its ray parameterization. Reconstructing a world
// point and transforming it back can lose thin-volume support at large offsets.
struct RayPoint {
    Float3 origin, direction;
    Float distance, limit;
};
// Shared by traversal and event-local phase queries. Directions are transformed
// without normalization, so t stays in world metres and support is [enter,exit).
struct RayRegionGeometry {
    const GpuVolume *region;
    Float3 origin, direction;
    Float enter = 0.f, exit;
    Bool intersects = true;
    RayRegionGeometry(const GpuVolume &v, V3 o, V3 d, F limit, UInt medium = UInt{0u})
        : region(&v), origin(transformed(v.world_to_local, o, true)),
          direction(transformed(v.world_to_local, d, false)), exit(limit) {
        if (v.medium_id) intersects = medium == v.medium_id;
        const float lo[]{v.bounds.min.x, v.bounds.min.y, v.bounds.min.z},
            hi[]{v.bounds.max.x, v.bounds.max.y, v.bounds.max.z};
        auto axis = [&](F p, F w, unsigned a) {
            if_else(
                w == 0.f, [&] { if_((p < lo[a]) | (p > hi[a]), [&] { intersects = false; }); },
                [&] {
                    const auto a0 = (lo[a] - p) / w, a1 = (hi[a] - p) / w;
                    enter = maximum(enter, minimum(a0, a1));
                    exit = minimum(exit, maximum(a0, a1));
                });
        };
        if (!v.unbounded) {
            axis(extract<0>(origin), extract<0>(direction), 0);
            axis(extract<1>(origin), extract<1>(direction), 1);
            axis(extract<2>(origin), extract<2>(direction), 2);
        }
        intersects = intersects & (exit > enter);
    }
    Bool active(F t) const { return intersects & (t >= enter) & (t < exit); }
};
// Event-local queries retain their convenient owning interface. Persistent ray
// traversal instead shares the geometry and gives each cursor its own accessor.
struct RayDensityQuery : RayRegionGeometry {
    std::unique_ptr<NanoAccessor> reader;
    RayDensityQuery(const GpuVolume &v, V3 o, V3 d, F limit, UInt medium = UInt{0u})
        : RayRegionGeometry(v, o, d, limit, medium) {
        if (v.grid) reader = std::make_unique<NanoAccessor>(v.density, v.root_byte);
    }
    Float density(F t) {
        Float result = 0.f;
        if_(active(t), [&] { result = density_at(*region, origin + scale(direction, t), reader.get()); });
        return result;
    }
};
inline Float3 emission_at(const GpuVolume &region, V3 local, F density) {
    Float3 result = scale(Float3{to_runes(region.emission)}, density);
    if (region.thermal) {
        NanoAccessor temperature(region.temperature, region.temperature_root);
        const auto p = transformed(region.local_to_temperature, local, true);
        Float value = 0.f;
        if (region.temperature_varying)
            if_(contains(region.temperature_bounds, p), [&] { value = temperature.trilinear(p); });
        const auto kelvin = (value - region.temperature_offset) * region.temperature_scale;
        if_(kelvin > 100.f, [&] {
            const auto coordinate = clamp(kelvin * (8192.f / 50000.f), 0.f, 8192.f);
            const auto index = cast<unsigned>(minimum(coordinate, 8191.f));
            const auto fraction = coordinate - cast<float>(index);
            const auto rgb = scale(region.blackbody->read(index), 1.f - fraction) +
                             scale(region.blackbody->read(index + 1u), fraction);
            result = result + scale(Float3{to_runes(region.sigma_a)} * rgb, density * region.emission_scale);
        });
    }
    return result;
}
} // namespace sowilo::gpu::volume
