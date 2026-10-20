#pragma once

#include "surface/material_resources.hpp"

namespace sowilo::dsl {

inline void map_surface(const MaterialResources &materials, U index, Surface &surface) {
    if (!has_feature(materials.features, MaterialFeature::SurfaceMapping)) return;
    const auto roots = materials.mapping_roots->read(index);
    surface.mapping_branch.store(0u);
    if_(dot3(surface.raw_ns.load(), surface.ns.load()) < 0.f, [&] { surface.mapping_branch.store(4u); });
    Var<runes::float3> normal = surface.ns.load();
    if (materials.normal_maps)
        if_(extract<1>(roots) != 0u, [&] {
            const auto encoded = texture_value(materials.textures, extract<0>(roots), extract<1>(roots), surface.uv.load(),
                                               surface.footprint_u.load(), surface.footprint_v.load());
            const auto local = scale(encoded, 2.f) - splat(Float{1.f});
            const auto tangent = normalized(surface.dpdu.load());
            const auto bitangent = normalized(cross3(surface.ns.load(), tangent));
            normal.store(scale(tangent, extract<0>(local)) + scale(bitangent, extract<1>(local)) +
                         scale(surface.ns.load(), extract<2>(local)));
        });
    if (materials.bump_maps)
        if_(extract<3>(roots) != 0u, [&] {
            auto height = [&](V2 uv) {
                return extract<0>(texture_value(materials.textures, extract<2>(roots), extract<3>(roots), uv,
                                                surface.footprint_u.load(), surface.footprint_v.load()));
            };
            // Ray-cone footprints supply finite-difference steps when differentials
            // are unavailable. Keep every evaluation at the same texture LOD.
            Var<float> du = .5f * surface.footprint_u.load(), dv = .5f * surface.footprint_v.load();
            if_(du.load() == 0.f, [&] { du.store(.0005f); });
            if_(dv.load() == 0.f, [&] { dv.store(.0005f); });
            const auto h = height(surface.uv.load());
            const auto u = extract<0>(surface.uv.load()), v = extract<1>(surface.uv.load());
            const auto hu = (height(make_float2(u + du.load(), v)) - h) / du.load();
            const auto hv = (height(make_float2(u, v + dv.load())) - h) / dv.load();
            const auto dpdu = surface.dpdu.load() + scale(surface.ns.load(), hu) + scale(surface.dndu.load(), h);
            const auto dpdv = surface.dpdv.load() + scale(surface.ns.load(), hv) + scale(surface.dndv.load(), h);
            normal.store(cross3(dpdu, dpdv));
        });
    if_(finite3(normal.load()) & (dot3(normal.load(), normal.load()) > 1e-20f), [&] {
        surface.mapping_branch.store(surface.mapping_branch.load() | 1u);
        normal.store(normalized(normal.load()));
        if_(dot3(normal.load(), surface.ng.load()) < 0.f, [&] {
            normal.store(-normal.load());
            surface.mapping_branch.store(surface.mapping_branch.load() | 2u);
        });
        surface.ns.store(normal.load());
    });
}

} // namespace sowilo::dsl
