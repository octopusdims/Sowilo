#pragma once

#include "geometry/normals.hpp"
#include "integrator/manifold_chain.hpp"
#include "surface/mapping_differential.hpp"
#include "surface/roughness_differential.hpp"

namespace sowilo::gpu::manifold {

struct SmoothNormalDifferential {
    Var<runes::float3> grad_u, grad_v;
    Var<runes::float3> dn_du = runes::float3{}, dn_dv = runes::float3{};

    SmoothNormalDifferential(const GpuScene &scene, const Hit &hit, V3 oriented_normal)
        : grad_u{runes::float3{}}, grad_v{runes::float3{}} {
        const auto triangle = world_triangle(scene, hit.instance_index, hit.primitive_index);
        const auto area = cross3(triangle.e1, triangle.e2);
        const auto area_squared = dot3(area, area);
        grad_u.store(scale(cross3(triangle.e2, area), 1.f / area_squared));
        grad_v.store(scale(cross3(area, triangle.e1), 1.f / area_squared));

        const auto u = extract<0>(hit.barycentrics), v = extract<1>(hit.barycentrics);
        const auto normals = triangle_normals(scene, hit.instance_index, triangle, u, v);
        const auto normal_scale =
            maximum(absolute_max(normals.n0), maximum(absolute_max(normals.n1), absolute_max(normals.n2)));
        auto divide = [](V3 value, F divisor) {
            return make_float3(extract<0>(value) / divisor, extract<1>(value) / divisor, extract<2>(value) / divisor);
        };
        if_(normal_scale > 0.f, [&] {
            // Scale before interpolation and subtraction: weighted normals may span FP32.
            const auto n0 = divide(normals.n0, normal_scale), n1 = divide(normals.n1, normal_scale),
                       n2 = divide(normals.n2, normal_scale);
            const auto raw = scale(n0, 1.f - u - v) + scale(n1, u) + scale(n2, v);
            const auto magnitude = absolute_max(raw);
            // A vanishing interpolant uses the constant geometric fallback normal.
            if_(magnitude > 0.f, [&] {
                const auto scaled = divide(raw, magnitude);
                Var<float> inv_length = 1.f / sqrt(dot3(scaled, scaled));
                if_(dot3(scaled, oriented_normal) < 0.f, [&] { inv_length.store(-inv_length.load()); });
                auto derivative = [&](V3 delta) {
                    const auto tangent = delta - scale(oriented_normal, dot3(oriented_normal, delta));
                    return scale(divide(tangent, magnitude), inv_length.load());
                };
                dn_du.store(derivative(n1 - n0));
                dn_dv.store(derivative(n2 - n0));
            });
        });
    }

    Float3 evaluate(V3 dp) const {
        return scale(dn_du.load(), dot3(grad_u.load(), dp)) + scale(dn_dv.load(), dot3(grad_v.load(), dp));
    }
};

inline SurfaceDifferential surface_geometry_differential(const GpuScene &scene, const Hit &hit, const Surface &surface,
                                                         V3 dp, V3 d_wo, F cone_width, F d_cone_width) {
    const auto data = triangle_hit_data(scene, hit, true);
    const SmoothNormalDifferential normal{scene, hit, surface.ns.load()};
    const auto dn = normal.evaluate(dp), n = surface.ns.load();
    const auto raw_b = cross3(n, data.dpdu.load()), d_raw_b = cross3(dn, data.dpdu.load());
    const auto raw_t = cross3(raw_b, n);
    Var<runes::float3> dt = cross3(d_raw_b, n) + cross3(raw_b, dn), db = d_raw_b;
    // A medium-interface orientation can flip ns after geometric derivatives
    // were constructed. Preserve the stored frame's actual orientation.
    if_(dot3(raw_b, surface.dpdv.load()) < 0.f, [&] { db.store(-db.load()); });
    if_(dot3(raw_t, raw_t) < 1e-20f, [&] {
        const Frame frame{n};
        Var<runes::float3> up = runes::float3{0, 0, 1};
        if_(absolute(extract<2>(n)) >= .9999f, [&] { up.store(runes::float3{0, 1, 0}); });
        const auto tangent_derivative = normalization_derivative(cross3(up.load(), n), cross3(up.load(), dn));
        dt.store(tangent_derivative);
        db.store(cross3(dn, frame.tangent.load()) + cross3(n, tangent_derivative));
        if_(dot3(frame.tangent.load(), surface.dpdu.load()) < 0.f, [&] { dt.store(-dt.load()); });
        if_(dot3(frame.bitangent.load(), surface.dpdv.load()) < 0.f, [&] { db.store(-db.load()); });
    });
    const auto cosine = dot3(surface.ng.load(), surface.wo.load());
    const auto denominator = maximum(absolute(cosine), 1e-6f);
    Var<float> d_cosine = dot3(surface.ng.load(), d_wo);
    if_(cosine < 0.f, [&] { d_cosine.store(-d_cosine.load()); });
    if_(absolute(cosine) <= 1e-6f, [&] { d_cosine.store(0.f); });
    const auto d_width = d_cone_width / denominator - cone_width * d_cosine.load() / (denominator * denominator);
    return {make_float2(dot3(data.grad_u, dp), dot3(data.grad_v, dp)),
            d_width * sqrt(dot3(data.grad_u, data.grad_u)),
            d_width * sqrt(dot3(data.grad_v, data.grad_v)),
            dn,
            dt.load(),
            db.load()};
}

struct ScatteringNormalDifferential {
    const Interaction &vertex;
    const Chain &chain;
    UInt index;
    SmoothNormalDifferential base;
    Float3 raw_tangent;
    ScatteringNormalDifferential(const GpuScene &scene, const Hit &hit, const Interaction &v, const Chain &c, U i,
                                 V3 smooth_normal)
        : vertex{v}, chain{c}, index{i},
          base{scene, hit, c.rough ? shading_frame(v.surface).normal : Float3{smooth_normal}},
          raw_tangent{triangle_hit_data(scene, hit, c.rough).dpdu.load()} {}
    Float3 evaluate(V3 dp) const {
        Var<runes::float3> result = base.evaluate(dp);
        if (chain.rough)
            if_(rough_vertex(vertex), [&] {
                const auto frame = microfacet_frame(vertex.surface, vertex.material);
                const auto n = frame.normal, t = frame.tangent.load(), b = frame.bitangent.load();
                const auto dn = result.load();
                Var<runes::float3> up = runes::float3{0, 0, 1};
                if_(absolute(extract<2>(n)) >= .9999f, [&] { up.store(runes::float3{0, 1, 0}); });
                Var<runes::float3> tangent_raw = cross3(up.load(), n), tangent_derivative = cross3(up.load(), dn);
                const auto projected = raw_tangent - scale(n, dot3(raw_tangent, n));
                if_((vertex.material.alpha_v.load() >= 0.f) &
                        (vertex.material.alpha_v.load() != vertex.material.alpha.load()) &
                        (dot3(projected, projected) > 1e-20f),
                    [&] {
                        tangent_raw.store(projected);
                        tangent_derivative.store(-scale(dn, dot3(raw_tangent, n)) - scale(n, dot3(raw_tangent, dn)));
                    });
                const auto dt = scale(tangent_derivative.load() - scale(t, dot3(t, tangent_derivative.load())),
                                      1.f / sqrt(dot3(tangent_raw.load(), tangent_raw.load())));
                const auto db = cross3(dn, t) + cross3(n, dt);
                const auto h = chain.offsets.values.read(index);
                result.store(scale(dt, extract<0>(h)) + scale(db, extract<1>(h)) + scale(dn, extract<2>(h)));
            });
        // Preserve the caller's smooth orientation and the BSDF's
        // outgoing-facing convention for conditional microfacet frames.
        return result.load();
    }
};

struct MappedVertexDifferential {
    Float3 normal, scattering_normal;
    Float broadening;
};

// The source tangent is the stored geometry frame, not the raw triangle edge:
// normal mapping rotates ns without rotating dpdu in ordinary BSDF evaluation.
inline MappedVertexDifferential mapped_vertex_differential(const GpuScene &scene, const GpuMaterials &materials,
                                                           const Hit &hit, const Interaction &vertex,
                                                           const Chain &chain, U index, V3 dp, V3 d_wo, F width,
                                                           F d_width) {
    const auto source =
        unmapped_interaction(scene, materials, hit, -vertex.surface.wo.load(), chain.rough, true, width);
    const auto geometry = surface_geometry_differential(scene, hit, source, dp, d_wo, width, d_width);
    const auto material_index = scene.instance_materials->read(hit.instance_index);
    const auto mapped = mapped_normal_differential(materials, material_index, source, geometry);
    Var<runes::float3> result = mapped.derivative;
    if (chain.rough) {
        if_(dot3(vertex.surface.ns.load(), vertex.surface.wo.load()) < 0.f, [&] { result.store(-result.load()); });
        if_(rough_vertex(vertex), [&] {
            const auto frame = microfacet_frame(vertex.surface, vertex.material);
            const auto n = frame.normal, dn = result.load();
            Var<runes::float3> up = runes::float3{0, 0, 1};
            if_(absolute(extract<2>(n)) >= .9999f, [&] { up.store(runes::float3{0, 1, 0}); });
            Var<runes::float3> raw = cross3(up.load(), n), derivative = cross3(up.load(), dn);
            const auto source_t = source.dpdu.load(), d_source_t = geometry.dpdu;
            const auto projected = source_t - scale(n, dot3(source_t, n));
            if_((vertex.material.alpha_v.load() >= 0.f) &
                    (vertex.material.alpha_v.load() != vertex.material.alpha.load()) &
                    (dot3(projected, projected) > 1e-20f),
                [&] {
                    raw.store(projected);
                    derivative.store(d_source_t - scale(dn, dot3(source_t, n)) -
                                     scale(n, dot3(d_source_t, n) + dot3(source_t, dn)));
                });
            const auto dt = normalization_derivative(raw.load(), derivative.load());
            const auto db = cross3(dn, frame.tangent.load()) + cross3(n, dt);
            const auto h = chain.offsets.values.read(index);
            const auto unnormalized = frame.world(h);
            result.store(normalization_derivative(unnormalized, scale(dt, extract<0>(h)) + scale(db, extract<1>(h)) +
                                                                    scale(dn, extract<2>(h))));
        });
    }
    Var<float> broadening = 0.f;
    if_(vertex.material.kind.load() == material_tag(MaterialKind::Conductor), [&] {
        const auto da = roughness_differential(materials, material_index, source, geometry, vertex.material);
        Var<float> alpha = vertex.material.alpha.load(), derivative = extract<0>(da);
        if (has_feature(materials.features, SceneFeature::Anisotropic))
            if_(alpha_y(vertex.material) > alpha.load(), [&] {
                alpha.store(alpha_y(vertex.material));
                derivative.store(extract<1>(da));
            });
        if_(alpha.load() > 0.f, [&] { broadening.store(derivative.load() / sqrt(alpha.load())); });
    });
    return {mapped.derivative, result.load(), broadening.load()};
}

inline Float3 reflect_derivative(V3 direction, V3 dd, V3 normal, V3 dn) {
    const auto ci = -dot3(direction, normal);
    const auto dci = -dot3(dd, normal) - dot3(direction, dn);
    return dd + scale(normal, 2.f * dci) + scale(dn, 2.f * ci);
}

} // namespace sowilo::gpu::manifold
