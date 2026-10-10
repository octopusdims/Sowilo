#pragma once

#include "surface/gpu_materials.hpp"

namespace sowilo::gpu {

// Bilinear/trilinear image reconstruction and box-filtered checkers are
// continuous across their reconstruction cells. Point checkers are separate
// pieces; compare integer cells, not just parity, to reject multi-cell jumps.
inline Bool same_texture_piece(const GpuMaterials &materials, U offset, U count, V4 a, V4 b) {
    Var<bool> same = true;
    if (has_feature(materials.features, SceneFeature::Checkers))
        for_(count, [&](UInt i) {
            const auto node = materials.texture_nodes->read(offset + i);
            if_(extract<0>(node) == static_cast<unsigned>(TextureOperation::Checker), [&] {
                const auto transform = materials.checker_transforms->read(extract<1>(node));
                auto axis = [&](F ua, F ub, F fa, F fb, F scale, F translate) {
                    const auto point_a = fa * absolute(scale) <= 1e-7f;
                    const auto point_b = fb * absolute(scale) <= 1e-7f;
                    same.store(same.load() & (point_a == point_b));
                    if_(point_a | point_b, [&] {
                        same.store(same.load() & (floor(ua * scale + translate) == floor(ub * scale + translate)));
                    });
                };
                axis(extract<0>(a), extract<0>(b), extract<2>(a), extract<2>(b), extract<0>(transform),
                     extract<2>(transform));
                axis(extract<1>(a), extract<1>(b), extract<3>(a), extract<3>(b), extract<1>(transform),
                     extract<3>(transform));
            });
        });
    return same.load();
}

inline Float4 mapping_point(const Surface &s) {
    return make_float4(extract<0>(s.uv.load()), extract<1>(s.uv.load()), s.footprint_u.load(), s.footprint_v.load());
}

inline Bool same_mapping_piece(const GpuMaterials &materials, U index, V4 a, V4 b) {
    Var<bool> same = true;
    auto check = [&](U offset, U count, V4 x, V4 y) {
        same.store(same.load() & same_texture_piece(materials, offset, count, x, y));
    };
    if (has_feature(materials.features, SceneFeature::SurfaceMapping)) {
        const auto roots = materials.mapping_roots->read(index);
        check(extract<0>(roots), extract<1>(roots), a, b);
        check(extract<2>(roots), extract<3>(roots), a, b);
        // Bump evaluation samples the height at UV and two shifted UVs.
        for_(2u, [&](UInt axis) {
            auto shifted = [&](V4 point) {
                Var<float> u = extract<0>(point), v = extract<1>(point), step = .5f * extract<2>(point);
                if_(axis == 1u, [&] { step.store(.5f * extract<3>(point)); });
                if_(step.load() == 0.f, [&] { step.store(.0005f); });
                if_else(axis == 0u, [&] { u.store(u.load() + step.load()); }, [&] { v.store(v.load() + step.load()); });
                return make_float4(u.load(), v.load(), extract<2>(point), extract<3>(point));
            };
            check(extract<2>(roots), extract<3>(roots), shifted(a), shifted(b));
        });
    }
    if (has_feature(materials.features, SceneFeature::TextureGraph)) {
        const auto roots = materials.texture_roots->read(index);
        check(extract<2>(roots), extract<3>(roots), a, b);
    }
    if (has_feature(materials.features, SceneFeature::Anisotropic)) {
        const auto roots = materials.axis_roots->read(index);
        check(extract<0>(roots), extract<1>(roots), a, b);
        check(extract<2>(roots), extract<3>(roots), a, b);
    }
    return same.load();
}
} // namespace sowilo::gpu
