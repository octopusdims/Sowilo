#pragma once
#include "core/shader.hpp"

#include "surface/material_resources.hpp"

namespace sowilo::dsl {

inline Float3 tangent_space_normal(const TextureResources &textures, const TextureProgram &program, Float2 uv,
                                   Float footprint_u, Float footprint_v, Float3 ns, Float3 dpdu,
                                   Float3 metric = Float3{0.f}) {
    const auto local = texture_value(textures, program, uv, footprint_u, footprint_v, metric) * 2.f - 1.f;
    const auto tangent = normalize_safe(dpdu, 1e-30f);
    const auto bitangent = normalize_safe(cross(ns, tangent), 1e-30f);
    return tangent * local.x + bitangent * local.y + ns * local.z;
}

inline void map_surface(const MaterialResources &materials, UInt index, Var<sowilo::Surface> &surface) {
    if (!has_feature(materials.features, MaterialFeature::SurfaceMapping)) return;
    const auto mapping = materials.mappings->read(index);
    surface.mapping_branch = 0u;
    $if (dot(surface.raw_ns, surface.ns) < 0.f) {
        surface.mapping_branch = 4u;
    };
    Var normal = clone(surface.ns);
    $if (mapping.normal.count != 0u) {
        normal = tangent_space_normal(materials.textures, mapping.normal, surface.uv, surface.footprint_u,
                                      surface.footprint_v, surface.ns, surface.dpdu, surface.uv_metric);
    };
    $if (mapping.bump.count != 0u) {
        auto height = [&](Float2 uv) {
            return texture_value(materials.textures, mapping.bump, uv, surface.footprint_u, surface.footprint_v,
                                 surface.uv_metric)
                .x;
        };
        // Ray-cone footprints supply finite-difference steps when differentials
        // are unavailable. Keep every evaluation at the same texture LOD.
        Var du = .5f * surface.footprint_u, dv = .5f * surface.footprint_v;
        $if (du == 0.f) {
            du = .0005f;
        };
        $if (dv == 0.f) {
            dv = .0005f;
        };
        const auto h = height(surface.uv);
        const Float2 uv = surface.uv;
        const auto u = uv.x, v = uv.y;
        const auto hu = (height(make_float2(u + du, v)) - h) / du;
        const auto hv = (height(make_float2(u, v + dv)) - h) / dv;
        Var base_du = clone(surface.dpdu), base_dv = clone(surface.dpdv);
        Var normal_du = clone(surface.dndu), normal_dv = clone(surface.dndv);
        Var offset = clone(surface.ns);
        $if (mapping.object_space) {
            base_du = surface.uv_du;
            base_dv = surface.uv_dv;
            // Normalize the interpolated shading normal before transforming its derivative.
            normal_du =
                (normal_du - surface.ns * dot(surface.ns, normal_du)) * (1.f / surface.normal_interpolation_length);
            normal_dv =
                (normal_dv - surface.ns * dot(surface.ns, normal_dv)) * (1.f / surface.normal_interpolation_length);
            auto forward = [&](Float3 v) {
                return make_float3(dot(surface.object_x, v), dot(surface.object_y, v), dot(surface.object_z, v));
            };
            auto transpose = [&](Float3 v) {
                return surface.object_x * v.x + surface.object_y * v.y + surface.object_z * v.z;
            };
            const auto q = transpose(surface.ns);
            const auto inv_length = 1.f / max(length(q), 1e-20f);
            const auto object_normal = q * inv_length;
            auto derivative = [&](Float3 dn) {
                const auto dq = transpose(dn);
                return forward((dq - object_normal * dot(object_normal, dq)) * inv_length);
            };
            offset = forward(object_normal);
            normal_du = derivative(normal_du);
            normal_dv = derivative(normal_dv);
        };
        const auto dpdu = base_du + offset * hu + normal_du * h;
        const auto dpdv = base_dv + offset * hv + normal_dv * h;
        normal = cross(dpdu, dpdv);
    };
    $if (all(finite3(normal), dot(normal, normal) > 1e-20f)) {
        surface.mapping_branch = surface.mapping_branch | 1u;
        normal = normalize_safe(normal, 1e-30f);
        $if (dot(normal, surface.ng) < 0.f) {
            normal = -normal;
            surface.mapping_branch = surface.mapping_branch | 2u;
        };
        surface.ns = normal;
    };
}

} // namespace sowilo::dsl
