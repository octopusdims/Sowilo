#pragma once
#include "core/runes.hpp"
#include "surface/material.hpp"
#include "surface/material_feature.hpp"
#include "surface/bsdf.hpp"
#include "texture/resources.hpp"
#include <limits>

namespace sowilo {
class StartupMetrics;

struct MaterialResources {
    runes::Buffer<runes::float3> colors;
    runes::Buffer<runes::float4> absorption_thickness;
    runes::Buffer<runes::float2> alpha_eta;
    runes::Buffer<std::uint32_t> kinds, checker_indices;
    runes::Buffer<std::uint32_t> zero_absorption; // Allocated only for mixed plastic absorption.
    runes::Buffer<std::uint32_t> image_indices;
    TextureResources textures;
    runes::Buffer<runes::uint4> texture_roots;
    runes::Buffer<runes::uint4> mapping_roots; // Normal and bump {offset, count} pairs.
    runes::Buffer<runes::float4> transmission; // RGB transmittance, W diffuse scale.
    runes::Buffer<runes::uint2> transmission_roots;
    runes::Buffer<runes::float4> layer_albedo_phase;
    runes::Buffer<runes::float2> substrates; // Alpha, reflectance-to-eta/k flag.
    runes::Buffer<std::uint32_t> roughness_remaps;
    // Per-instance compiled cutout programs as {instruction offset, node count};
    // count == 0 means the instance is always opaque.
    runes::Buffer<runes::uint2> alpha_roots;
    std::uint32_t features{};
    unsigned mix_depth{};
    runes::Buffer<runes::float2> axis_roughness;
    runes::Buffer<runes::uint4> axis_roots, mix_roots;
    runes::Buffer<float> mix_amounts;
    bool normal_maps{}, bump_maps{}, roughness_maps{}, axis_maps{};
    bool color_maps{}, color_images{}, color_checkers{};
};
} // namespace sowilo

namespace sowilo::dsl {
inline UInt resolve_material(const MaterialResources &materials, U root, const Surface &surface, F random) {
    Var<std::uint32_t> index = root;
    if (!materials.mix_depth) return index.load();
    Var<float> draw = random;
    for_(0u, materials.mix_depth, 1u, [&](UInt) {
        if_(materials.kinds->read(index.load()) != material_tag(MaterialKind::Mix), [&] { break_(); });
        const auto node = materials.mix_roots->read(index.load());
        Var<float> amount = materials.mix_amounts->read(index.load());
        if (has_feature(materials.features, MaterialFeature::TextureGraph))
            if_(extract<3>(node) != 0u, [&] {
                amount.store(extract<0>(texture_value(materials.textures, extract<2>(node), extract<3>(node), surface.uv.load(),
                                                      surface.footprint_u.load(), surface.footprint_v.load())));
            });
        if_else(
            draw.load() < amount.load(),
            [&] {
                index.store(extract<1>(node));
                draw.store(draw.load() / amount.load());
            },
            [&] {
                index.store(extract<0>(node));
                draw.store((draw.load() - amount.load()) / (1.f - amount.load()));
            });
        draw.store(clamp(draw.load(), 0.f, 0x1.fffffep-1f));
    });
    return index.load();
}
inline BsdfParameters material_parameters(const MaterialResources &materials, U index, const Surface &surface) {
    Var<runes::float3> color = materials.colors->read(index);
    if (materials.color_checkers) {
        const auto checker_index = materials.checker_indices->read(index);
        if_(checker_index != ~0u, [&] {
            color.store(checker_color(materials.textures, checker_index, surface.uv.load(), surface.footprint_u.load(),
                                      surface.footprint_v.load()));
        });
    }
    if (materials.color_images) {
        const auto image_index = materials.image_indices->read(index);
        if_(image_index != ~0u, [&] {
            color.store(image_color(materials.textures.images, image_index, surface.uv.load(), surface.footprint_u.load(),
                                    surface.footprint_v.load()));
        });
    }
    const auto absorption = materials.absorption_thickness->read(index);
    const auto parameters = materials.alpha_eta->read(index);
    Var<float> alpha{extract<0>(parameters)};
    if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
        const auto roots = materials.texture_roots->read(index);
        if (materials.color_maps)
            if_(extract<1>(roots) != 0u, [&] {
                color.store(texture_value(materials.textures, extract<0>(roots), extract<1>(roots), surface.uv.load(),
                                          surface.footprint_u.load(), surface.footprint_v.load()));
            });
        if (materials.roughness_maps)
            if_(extract<3>(roots) != 0u, [&] {
                const auto source_roughness =
                    extract<0>(texture_value(materials.textures, extract<2>(roots), extract<3>(roots), surface.uv.load(),
                                             surface.footprint_u.load(), surface.footprint_v.load()));
                const auto roughness = maximum(source_roughness, .001f);
                alpha.store(roughness);
                if_(materials.roughness_remaps->read(index) != 0u, [&] { alpha.store(roughness * roughness); });
                const auto kind = materials.kinds->read(index);
                if_(((kind == material_tag(MaterialKind::Conductor)) |
                     (kind == material_tag(MaterialKind::Dielectric)) |
                     (kind == material_tag(MaterialKind::CoatedDiffuse)) |
                     (kind == material_tag(MaterialKind::CoatedConductor))) &
                        (source_roughness == 0.f),
                    [&] { alpha.store(0.f); });
            });
    }
    BsdfParameters result{materials.kinds->read(index), color.load(),          xyz(absorption), alpha.load(),
                          extract<1>(parameters),       extract<3>(absorption)};
    if (has_feature(materials.features, MaterialFeature::MixedPlasticAbsorption))
        result.zero_absorption.store(materials.zero_absorption->read(index) != 0u);
    if (has_feature(materials.features, MaterialFeature::Anisotropic)) {
        const auto axes = materials.axis_roughness->read(index);
        const auto roots = materials.axis_roots->read(index);
        auto axis = [&](F constant, U offset, U count) {
            Var<float> a = alpha.load(), r = constant;
            if (materials.axis_maps)
                if_(count > 0u, [&] {
                    r.store(extract<0>(texture_value(materials.textures, offset, count, surface.uv.load(),
                                                     surface.footprint_u.load(), surface.footprint_v.load())));
                });
            if_(r.load() >= 0.f, [&] {
                a.store(maximum(r.load(), .001f));
                if_(materials.roughness_remaps->read(index) != 0u, [&] { a.store(a.load() * a.load()); });
                if_((r.load() == 0.f) & (result.kind.load() != material_tag(MaterialKind::Plastic)),
                    [&] { a.store(0.f); });
            });
            return a.load();
        };
        result.alpha.store(axis(extract<0>(axes), extract<0>(roots), extract<1>(roots)));
        result.alpha_v.store(axis(extract<1>(axes), extract<2>(roots), extract<3>(roots)));
        if_((result.alpha.load() > 0.f) | (result.alpha_v.load() > 0.f), [&] {
            result.alpha.store(maximum(result.alpha.load(), 1e-6f));
            result.alpha_v.store(maximum(result.alpha_v.load(), 1e-6f));
        });
    }
    if (materials.features & coating_features)
        if_((result.kind.load() == material_tag(MaterialKind::CoatedDiffuse)) |
                (result.kind.load() == material_tag(MaterialKind::CoatedConductor)),
            [&] {
                const auto layer = materials.layer_albedo_phase->read(index);
                result.layer_albedo.store(xyz(layer));
                result.phase_g.store(extract<3>(layer));
                if_(result.kind.load() == material_tag(MaterialKind::CoatedConductor), [&] {
                    const auto substrate = materials.substrates->read(index);
                    result.substrate_alpha.store(extract<0>(substrate));
                    if_(extract<1>(substrate) != 0.f, [&] {
                        auto k = [](F r) {
                            const auto value = clamp(r, 0.f, .9999f);
                            return 2.f * sqrt(value / (1.f - value));
                        };
                        result.absorption.store(make_float3(k(extract<0>(color.load())), k(extract<1>(color.load())),
                                                            k(extract<2>(color.load()))));
                        result.color.store(splat(Float{1.f}));
                    });
                    result.color.store(scale(result.color.load(), 1.f / result.eta.load()));
                    result.absorption.store(scale(result.absorption.load(), 1.f / result.eta.load()));
                });
            });
    if (has_feature(materials.features, MaterialFeature::DiffuseTransmission))
        if_(result.kind.load() == material_tag(MaterialKind::DiffuseTransmission), [&] {
            const auto transmission = materials.transmission->read(index);
            Var<runes::float3> transmittance = xyz(transmission);
            if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
                const auto roots = materials.transmission_roots->read(index);
                if_(extract<1>(roots) != 0u, [&] {
                    transmittance.store(texture_value(materials.textures, extract<0>(roots), extract<1>(roots),
                                                      surface.uv.load(), surface.footprint_u.load(),
                                                      surface.footprint_v.load()));
                });
            }
            const auto factor = extract<3>(transmission);
            auto scaled = [&](V3 v) {
                return make_float3(minimum(factor * extract<0>(v), 1.f), minimum(factor * extract<1>(v), 1.f),
                                   minimum(factor * extract<2>(v), 1.f));
            };
            result.color.store(scaled(color.load()));
            result.transmittance.store(scaled(transmittance.load()));
        });
    return result;
}
} // namespace sowilo::dsl
