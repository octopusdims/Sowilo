#pragma once
#include "core/runes.hpp"
#include "surface/material.hpp"
#include "surface/material_types.hpp"
#include "surface/layered_record.hpp"
#include "surface/material_feature.hpp"
#include "surface/bsdf.hpp"
#include "texture/resources.hpp"

namespace sowilo {
class StartupMetrics;

struct MaterialResources {
    runes::ImmutableBuffer<MaterialCoefficients> coefficients;
    runes::ImmutableBuffer<MaterialTextures> bindings;
    TextureResources textures;
    runes::ImmutableBuffer<MaterialMapping> mappings;
    runes::ImmutableBuffer<MaterialTransmission> transmission;
    runes::ImmutableBuffer<MaterialLayer> layers;
    // Per-instance programs; count == 0 means the instance is always opaque.
    runes::ImmutableBuffer<TextureProgram> alpha_programs;
    std::uint32_t features{};
    // Actual registered algorithms, independent of material parameter values,
    // instance count and the compiler's optional numeric fact budget.
    runes::DispatchCandidates bsdf_candidates;
    unsigned mix_depth{};
    unsigned layer_stack_depth{};
    runes::ImmutableBuffer<LayerNode> stack_nodes;
    runes::ImmutableBuffer<std::uint32_t> stack_interfaces;
    runes::ImmutableBuffer<LayerMedium> stack_media;
    runes::ImmutableBuffer<MaterialAxes> axes;
    runes::ImmutableBuffer<MaterialMix> mixes;
};
} // namespace sowilo

namespace sowilo::dsl {
inline UInt resolve_material(const MaterialResources &materials, U root, const Surface &surface, F random) {
    Var<std::uint32_t> index = root;
    if (!materials.mix_depth) return index.load();
    Var<float> draw = random;
    for_(0u, materials.mix_depth, 1u, [&](UInt) {
        if_(materials.coefficients->at(index.load()).kind.load() != material_tag(MaterialKind::Mix), [&] { break_(); });
        const auto node = materials.mixes->read(index.load());
        Var<float> amount = node.amount;
        if (has_feature(materials.features, MaterialFeature::TextureGraph))
            if_(node.texture.count != 0u, [&] {
                amount.store(extract<0>(texture_value(materials.textures, node.texture, surface.uv, surface.footprint_u,
                                                      surface.footprint_v)));
            });
        if_else(
            draw.load() < amount.load(),
            [&] {
                index.store(node.second);
                draw.store(draw.load() / amount.load());
            },
            [&] {
                index.store(node.first);
                draw.store((draw.load() - amount.load()) / (1.f - amount.load()));
            });
        draw.store(clamp(draw.load(), 0.f, 0x1.fffffep-1f));
    });
    return index.load();
}
inline BsdfParameters material_parameters(const MaterialResources &materials, U index, const Surface &surface) {
    const auto coefficients = materials.coefficients->read(index);
    const auto bindings = materials.bindings->read(index);
    Var<runes::float3> color = coefficients.color;
    if (!materials.textures.checkers.empty()) {
        const auto checker_index = bindings.checker;
        if_(checker_index != ~0u, [&] {
            color.store(
                checker_color(materials.textures, checker_index, surface.uv, surface.footprint_u, surface.footprint_v));
        });
    }
    if (!materials.textures.images.info.empty()) {
        const auto image_index = bindings.image;
        if_(image_index != ~0u, [&] {
            color.store(image_color(materials.textures.images, image_index, surface.uv, surface.footprint_u,
                                    surface.footprint_v));
        });
    }
    Var<float> alpha{coefficients.alpha};
    if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
        if_(bindings.color.count != 0u, [&] {
            color.store(texture_value(materials.textures, bindings.color, surface.uv, surface.footprint_u,
                                      surface.footprint_v));
        });
        if_(bindings.roughness.count != 0u, [&] {
            const auto source_roughness = extract<0>(texture_value(materials.textures, bindings.roughness, surface.uv,
                                                                   surface.footprint_u, surface.footprint_v));
            const auto roughness = maximum(source_roughness, .001f);
            alpha.store(roughness);
            if_(bindings.remap_roughness, [&] { alpha.store(roughness * roughness); });
            const auto kind = coefficients.kind;
            if_(((kind == material_tag(MaterialKind::Conductor)) | (kind == material_tag(MaterialKind::Dielectric)) |
                 (kind == material_tag(MaterialKind::CoatedDiffuse)) |
                 (kind == material_tag(MaterialKind::CoatedConductor))) &
                    (source_roughness == 0.f),
                [&] { alpha.store(0.f); });
        });
    }
    Var<sowilo::BsdfParameters> result{coefficients.kind, color.load(),     coefficients.absorption,
                                       alpha.load(),      coefficients.eta, coefficients.thickness};
    if (has_feature(materials.features, MaterialFeature::Anisotropic)) {
        const auto axes = materials.axes->read(index);
        auto axis = [&](F constant, const TextureProgram &program) {
            Var<float> a = alpha.load(), r = constant;
            if (!materials.textures.instructions.empty())
                if_(program.count > 0u, [&] {
                    r.store(extract<0>(texture_value(materials.textures, program, surface.uv, surface.footprint_u,
                                                     surface.footprint_v)));
                });
            if_(r.load() >= 0.f, [&] {
                a.store(maximum(r.load(), .001f));
                if_(bindings.remap_roughness, [&] { a.store(a.load() * a.load()); });
                if_((r.load() == 0.f) & (result.kind.load() != material_tag(MaterialKind::Plastic)),
                    [&] { a.store(0.f); });
            });
            return a.load();
        };
        result.alpha.store(axis(extract<0>(axes.roughness), axes.u));
        result.alpha_v.store(axis(extract<1>(axes.roughness), axes.v));
        if_((result.alpha.load() > 0.f) | (result.alpha_v.load() > 0.f), [&] {
            result.alpha.store(maximum(result.alpha.load(), 1e-6f));
            result.alpha_v.store(maximum(result.alpha_v.load(), 1e-6f));
        });
    }
    if (materials.features & coating_features)
        if_((result.kind.load() == material_tag(MaterialKind::CoatedDiffuse)) |
                (result.kind.load() == material_tag(MaterialKind::CoatedConductor)),
            [&] {
                const auto layer = materials.layers->read(index);
                result.layer_albedo.store(layer.albedo);
                result.phase_g.store(layer.phase_g);
                if_(result.kind.load() == material_tag(MaterialKind::CoatedConductor), [&] {
                    result.substrate_alpha.store(layer.substrate_alpha);
                    if_(layer.substrate_reflectance, [&] {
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
            Var<runes::float3> transmittance = transmission.color;
            if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
                if_(transmission.texture.count != 0u, [&] {
                    transmittance.store(texture_value(materials.textures, transmission.texture, surface.uv,
                                                      surface.footprint_u, surface.footprint_v));
                });
            }
            const auto factor = transmission.scale;
            auto scaled = [&](V3 v) {
                return make_float3(minimum(factor * extract<0>(v), 1.f), minimum(factor * extract<1>(v), 1.f),
                                   minimum(factor * extract<2>(v), 1.f));
            };
            result.color.store(scaled(color.load()));
            result.transmittance.store(scaled(transmittance.load()));
        });
    return result.load();
}
} // namespace sowilo::dsl
