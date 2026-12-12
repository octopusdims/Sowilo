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
        Var<runes::float3> base_du = surface.dpdu.load(), base_dv = surface.dpdv.load();
        Var<runes::float3> normal_du = surface.dndu.load(), normal_dv = surface.dndv.load();
        Var<runes::float3> offset = surface.ns.load();
        if_(mapping.object_space, [&] {
            base_du = surface.uv_du.load();
            base_dv = surface.uv_dv.load();
            // Normalize the interpolated shading normal before transforming its derivative.
            normal_du = scale(normal_du - scale(surface.ns, dot3(surface.ns, normal_du)),
                              1.f / surface.normal_interpolation_length);
            normal_dv = scale(normal_dv - scale(surface.ns, dot3(surface.ns, normal_dv)),
                              1.f / surface.normal_interpolation_length);
            auto forward = [&](V3 v) {
                return make_float3(dot3(surface.object_x, v), dot3(surface.object_y, v), dot3(surface.object_z, v));
            };
            auto transpose = [&](V3 v) {
                return scale(surface.object_x, extract<0>(v)) + scale(surface.object_y, extract<1>(v)) +
                       scale(surface.object_z, extract<2>(v));
            };
            const auto q = transpose(surface.ns);
            const auto inv_length = 1.f / maximum(sqrt(dot3(q, q)), 1e-20f);
            const auto object_normal = scale(q, inv_length);
            auto derivative = [&](V3 dn) {
                const auto dq = transpose(dn);
                return forward(scale(dq - scale(object_normal, dot3(object_normal, dq)), inv_length));
            };
            offset = forward(object_normal);
            normal_du = derivative(normal_du);
            normal_dv = derivative(normal_dv);
        });
        const auto dpdu = base_du + scale(offset, hu) + scale(normal_du, h);
        const auto dpdv = base_dv + scale(offset, hv) + scale(normal_dv, h);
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
