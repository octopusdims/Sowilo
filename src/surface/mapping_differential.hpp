#pragma once

#include "surface/mapping.hpp"
#include "texture/differential.hpp"

namespace sowilo::gpu {

struct SurfaceDifferential {
    Float2 uv{runes::float2{}};
    Float footprint_u{0.f}, footprint_v{0.f};
    Float3 ns{runes::float3{}}, dpdu{runes::float3{}}, dpdv{runes::float3{}};
    Float3 dndu{runes::float3{}}, dndv{runes::float3{}};
};

inline Float3 normalization_derivative(V3 value, V3 derivative) {
    const auto magnitude =
        maximum(maximum(absolute(extract<0>(value)), absolute(extract<1>(value))), absolute(extract<2>(value)));
    auto divide = [&](V3 vector) {
        return make_float3(extract<0>(vector) / magnitude, extract<1>(vector) / magnitude,
                           extract<2>(vector) / magnitude);
    };
    const auto scaled = divide(value), d = divide(derivative);
    const auto inverse_length = 1.f / sqrt(dot3(scaled, scaled));
    const auto n = scale(scaled, inverse_length);
    return scale(d - scale(n, dot3(n, d)), inverse_length);
}

// Differentiate exactly the existing normal/bump mapping convention, including
// rotating frames and the footprint-dependent forward bump step. The input
// surface and derivative must describe the unmapped geometry at the same point.
inline TextureDifferential mapped_normal_differential(const GpuMaterials &materials, U index, const Surface &surface,
                                                      const SurfaceDifferential &d) {
    if (!has_feature(materials.features, SceneFeature::SurfaceMapping)) return {surface.ns.load(), d.ns};
    const auto roots = materials.mapping_roots->read(index);
    Var<runes::float3> normal = surface.ns.load(), derivative = d.ns;
    if (materials.normal_maps)
        if_(extract<1>(roots) != 0u, [&] {
            const auto texture = texture_differential(materials, extract<0>(roots), extract<1>(roots),
                                                      surface.uv.load(), d.uv, surface.footprint_u.load(),
                                                      surface.footprint_v.load(), d.footprint_u, d.footprint_v);
            const auto local = scale(texture.value, 2.f) - splat(Float{1.f}), dl = scale(texture.derivative, 2.f);
            const auto tangent = normalized(surface.dpdu.load());
            const auto dt = normalization_derivative(surface.dpdu.load(), d.dpdu);
            const auto raw_b = cross3(surface.ns.load(), tangent);
            const auto bitangent = normalized(raw_b);
            const auto db = normalization_derivative(raw_b, cross3(d.ns, tangent) + cross3(surface.ns.load(), dt));
            normal.store(scale(tangent, extract<0>(local)) + scale(bitangent, extract<1>(local)) +
                         scale(surface.ns.load(), extract<2>(local)));
            derivative.store(scale(dt, extract<0>(local)) + scale(tangent, extract<0>(dl)) +
                             scale(db, extract<1>(local)) + scale(bitangent, extract<1>(dl)) +
                             scale(d.ns, extract<2>(local)) + scale(surface.ns.load(), extract<2>(dl)));
        });
    if (materials.bump_maps)
        if_(extract<3>(roots) != 0u, [&] {
            auto height = [&](V2 uv, V2 d_uv) {
                return texture_differential(materials, extract<2>(roots), extract<3>(roots), uv, d_uv,
                                            surface.footprint_u.load(), surface.footprint_v.load(), d.footprint_u,
                                            d.footprint_v);
            };
            Var<float> du = .5f * surface.footprint_u.load(), dv = .5f * surface.footprint_v.load();
            Var<float> ddu = .5f * d.footprint_u, ddv = .5f * d.footprint_v;
            if_(du.load() == 0.f, [&] {
                du.store(.0005f);
                ddu.store(0.f);
            });
            if_(dv.load() == 0.f, [&] {
                dv.store(.0005f);
                ddv.store(0.f);
            });
            const auto h = height(surface.uv.load(), d.uv);
            const auto u = extract<0>(surface.uv.load()), v = extract<1>(surface.uv.load());
            const auto hu =
                height(make_float2(u + du.load(), v), make_float2(extract<0>(d.uv) + ddu.load(), extract<1>(d.uv)));
            const auto hv =
                height(make_float2(u, v + dv.load()), make_float2(extract<0>(d.uv), extract<1>(d.uv) + ddv.load()));
            const auto value = extract<0>(h.value), dh = extract<0>(h.derivative);
            const auto u_slope = (extract<0>(hu.value) - value) / du.load();
            const auto v_slope = (extract<0>(hv.value) - value) / dv.load();
            const auto d_u_slope = (extract<0>(hu.derivative) - dh - u_slope * ddu.load()) / du.load();
            const auto d_v_slope = (extract<0>(hv.derivative) - dh - v_slope * ddv.load()) / dv.load();
            const auto a = surface.dpdu.load() + scale(surface.ns.load(), u_slope) + scale(surface.dndu.load(), value);
            const auto b = surface.dpdv.load() + scale(surface.ns.load(), v_slope) + scale(surface.dndv.load(), value);
            const auto da = d.dpdu + scale(d.ns, u_slope) + scale(surface.ns.load(), d_u_slope) + scale(d.dndu, value) +
                            scale(surface.dndu.load(), dh);
            const auto db = d.dpdv + scale(d.ns, v_slope) + scale(surface.ns.load(), d_v_slope) + scale(d.dndv, value) +
                            scale(surface.dndv.load(), dh);
            normal.store(cross3(a, b));
            derivative.store(cross3(da, b) + cross3(a, db));
        });
    Var<runes::float3> result = surface.ns.load(), result_derivative = d.ns;
    if_(finite3(normal.load()) & (dot3(normal.load(), normal.load()) > 1e-20f), [&] {
        result.store(normalized(normal.load()));
        result_derivative.store(normalization_derivative(normal.load(), derivative.load()));
        if_(dot3(result.load(), surface.ng.load()) < 0.f, [&] {
            result.store(-result.load());
            result_derivative.store(-result_derivative.load());
        });
    });
    return {result.load(), result_derivative.load()};
}

} // namespace sowilo::gpu
