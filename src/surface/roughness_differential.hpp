#pragma once

#include "surface/mapping_differential.hpp"

namespace sowilo::gpu {

// Directional derivatives of the effective GGX alpha_x/alpha_y. Values and
// branching follow material_parameters; zero-roughness and remap boundaries
// are separate pieces, not smoothed into artificial continuous lobes.
inline Float2 roughness_differential(const GpuMaterials &materials, U index, const Surface &surface,
                                     const SurfaceDifferential &d, const BsdfParameters &value) {
    auto texture = [&](U offset, U count) {
        return texture_differential(materials, offset, count, surface.uv.load(), d.uv, surface.footprint_u.load(),
                                    surface.footprint_v.load(), d.footprint_u, d.footprint_v);
    };
    auto remap = [&](F roughness, F derivative) {
        Var<float> result = derivative;
        if_(roughness <= .001f, [&] { result.store(0.f); });
        if_(materials.roughness_remaps->read(index) != 0u,
            [&] { result.store(2.f * maximum(roughness, .001f) * result.load()); });
        return result.load();
    };
    Var<float> base = 0.f;
    if (has_feature(materials.features, SceneFeature::TextureGraph)) {
        const auto roots = materials.texture_roots->read(index);
        if_(extract<3>(roots) != 0u, [&] {
            const auto value = texture(extract<2>(roots), extract<3>(roots));
            base.store(remap(extract<0>(value.value), extract<0>(value.derivative)));
        });
    }
    Var<float> x = base.load(), y = base.load();
    if (has_feature(materials.features, SceneFeature::Anisotropic)) {
        const auto axes = materials.axis_roughness->read(index);
        const auto roots = materials.axis_roots->read(index);
        auto axis = [&](F constant, U offset, U count) {
            Var<float> r = constant, dr = 0.f, result = base.load();
            if (has_feature(materials.features, SceneFeature::TextureGraph))
                if_(count > 0u, [&] {
                    const auto value = texture(offset, count);
                    r.store(extract<0>(value.value));
                    dr.store(extract<0>(value.derivative));
                });
            if_(r.load() >= 0.f, [&] { result.store(remap(r.load(), dr.load())); });
            return result.load();
        };
        x.store(axis(extract<0>(axes), extract<0>(roots), extract<1>(roots)));
        y.store(axis(extract<1>(axes), extract<2>(roots), extract<3>(roots)));
        if_(value.alpha.load() <= 1e-6f, [&] { x.store(0.f); });
        if_(alpha_y(value) <= 1e-6f, [&] { y.store(0.f); });
    }
    return make_float2(x.load(), y.load());
}

} // namespace sowilo::gpu
