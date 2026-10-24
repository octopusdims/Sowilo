#pragma once

#include "surface/material_resources.hpp"

namespace sowilo::dsl {

inline void map_surface(const MaterialResources &materials, U index, Var<sowilo::Surface> &surface) {
    if (!has_feature(materials.features, MaterialFeature::SurfaceMapping)) return;
    const auto mapping = materials.mappings->read(index);
    surface.mapping_branch = 0u;
    if_(dot3(surface.raw_ns, surface.ns) < 0.f, [&] { surface.mapping_branch = 4u; });
    Var<runes::float3> normal = surface.ns.load();
    if_(mapping.normal.count != 0u, [&] {
        const auto encoded =
            texture_value(materials.textures, mapping.normal, surface.uv, surface.footprint_u, surface.footprint_v);
        const auto local = scale(encoded, 2.f) - splat(Float{1.f});
        const auto tangent = normalized(surface.dpdu);
        const auto bitangent = normalized(cross3(surface.ns, tangent));
        normal = scale(tangent, extract<0>(local)) + scale(bitangent, extract<1>(local)) +
                 scale(surface.ns, extract<2>(local));
    });
    if_(mapping.bump.count != 0u, [&] {
        auto height = [&](V2 uv) {
            return extract<0>(
                texture_value(materials.textures, mapping.bump, uv, surface.footprint_u, surface.footprint_v));
        };
        // Ray-cone footprints supply finite-difference steps when differentials
        // are unavailable. Keep every evaluation at the same texture LOD.
        Var<float> du = .5f * surface.footprint_u, dv = .5f * surface.footprint_v;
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
        surface.mapping_branch = surface.mapping_branch | 1u;
        normal = normalized(normal);
        if_(dot3(normal, surface.ng) < 0.f, [&] {
            normal = -normal;
            surface.mapping_branch = surface.mapping_branch | 2u;
        });
        surface.ns = normal;
    });
}

} // namespace sowilo::dsl
