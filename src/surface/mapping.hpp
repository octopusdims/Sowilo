#pragma once

#include "surface/gpu_materials.hpp"

namespace sowilo::gpu {

inline void map_surface(const GpuMaterials &materials, U index, Surface &surface) {
    if (!has_feature(materials.features, SceneFeature::SurfaceMapping)) return;
    const auto roots = materials.mapping_roots->read(index);
    Float3 normal = surface.ns;
    if_(extract<1>(roots) != 0u, [&] {
        const auto encoded = texture_value(materials, extract<0>(roots), extract<1>(roots), surface.uv,
                                           surface.footprint_u, surface.footprint_v);
        const auto local = scale(encoded, 2.f) - splat(Float{1.f});
        const auto tangent = normalized(surface.dpdu);
        const auto bitangent = normalized(cross3(surface.ns, tangent));
        normal = scale(tangent, extract<0>(local)) + scale(bitangent, extract<1>(local)) +
                 scale(surface.ns, extract<2>(local));
    });
    if_(extract<3>(roots) != 0u, [&] {
        auto height = [&](V2 uv) {
            return extract<0>(texture_value(materials, extract<2>(roots), extract<3>(roots), uv, surface.footprint_u,
                                            surface.footprint_v));
        };
        // Ray-cone footprints supply finite-difference steps when differentials
        // are unavailable. Keep every evaluation at the same texture LOD.
        Float du = .5f * surface.footprint_u, dv = .5f * surface.footprint_v;
        if_(du == 0.f, [&] { du = .0005f; });
        if_(dv == 0.f, [&] { dv = .0005f; });
        const auto h = height(surface.uv);
        const auto u = extract<0>(surface.uv), v = extract<1>(surface.uv);
        const auto hu = (height(make_float2(u + du, v)) - h) / du;
        const auto hv = (height(make_float2(u, v + dv)) - h) / dv;
        const auto dpdu = surface.dpdu + scale(surface.ns, hu) + scale(surface.dndu, h);
        const auto dpdv = surface.dpdv + scale(surface.ns, hv) + scale(surface.dndv, h);
        normal = cross3(dpdu, dpdv);
    });
    if_(finite3(normal) & (dot3(normal, normal) > 1e-20f), [&] {
        normal = normalized(normal);
        if_(dot3(normal, surface.ng) < 0.f, [&] { normal = -normal; });
        surface.ns = normal;
    });
}

} // namespace sowilo::gpu
