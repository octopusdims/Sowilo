#pragma once
#include "core/runes.hpp"
#include "volume/gpu_volumes.hpp"
#include "volume/nano_reader.hpp"

namespace sowilo::gpu::volume {
inline Float3 transformed(const Mat4 &m, V3 p, bool point) {
    auto row = [&](unsigned r) {
        auto v = extract<0>(p) * m(r,0) + extract<1>(p) * m(r,1) + extract<2>(p) * m(r,2);
        if (point) v = v + m(r,3);
        return v;
    };
    return make_float3(row(0), row(1), row(2));
}
struct Coefficients {
    Float3 extinction = runes::float3{}, scattering = runes::float3{};
};
// Point queries include both faces; ray traversal separately uses [enter, exit).
inline Bool contains(const VolumeBounds &b, V3 p) {
    return (extract<0>(p) >= b.min.x) & (extract<0>(p) <= b.max.x) &
        (extract<1>(p) >= b.min.y) & (extract<1>(p) <= b.max.y) & (extract<2>(p) >= b.min.z) & (extract<2>(p) <= b.max.z);
}

// The caller decides whether the point is inside the region. Ray queries pass
// their persistent cache; event-local phase queries create a short-lived reader.
inline Float density_at(const GpuVolume &region, V3 local, NanoAccessor *cached = nullptr) {
    if (!region.grid) return Float{1.f};
    if (cached) return cached->trilinear(local) * region.density_scale;
    NanoAccessor reader(region.density,region.root_byte);
    return reader.trilinear(local) * region.density_scale;
}
} // namespace sowilo::gpu::volume
