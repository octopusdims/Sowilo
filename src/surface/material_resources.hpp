#pragma once
#include "core/runes.hpp"
#include "core/spectral_sampling.hpp"
#include "surface/material.hpp"
#include "surface/material_types.hpp"
#include "surface/layered_record.hpp"
#include "surface/material_feature.hpp"
#include "surface/scattering.hpp"
#include "texture/resources.hpp"
#include <runes/dsl/dispatch.hpp>
#include <optional>

namespace sowilo {
class StartupMetrics;

struct MaterialResources {
    runes::ImmutableBuffer<MaterialCoefficients> coefficients;
    runes::ImmutableBuffer<MaterialTextures> bindings;
    TextureResources textures;
    runes::ImmutableBuffer<MaterialMapping> mappings;
    runes::ImmutableBuffer<MaterialTransmission> transmission;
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
    runes::ImmutableBuffer<MaterialSpectra> spectra;
    runes::ImmutableBuffer<MaterialPrincipled> principled;
    runes::ImmutableBuffer<runes::float2> spectral_knots;
};
} // namespace sowilo

namespace sowilo::dsl {
inline Float3 texture_value(const TextureResources &textures, const TextureProgram &program, const Surface &surface) {
    return texture_value(textures, program, surface.uv, surface.footprint_u, surface.footprint_v);
}
inline Float mix_amount(const MaterialResources &materials, const Value<sowilo::MaterialMix> &mix,
                        const Surface &surface) {
    Var<float> amount = mix.amount;
    if (has_feature(materials.features, MaterialFeature::TextureGraph))
        if_(mix.texture.count != 0u, [&] {
            amount = extract<0>(
                texture_value(materials.textures, mix.texture, surface));
        });
    return amount.load();
}

inline UInt resolve_material(const MaterialResources &materials, U root, const Surface &surface, F random) {
    Var<std::uint32_t> index = root;
    if (!materials.mix_depth) return index.load();
    Var<float> draw = random;
    for_(0u, materials.mix_depth, 1u, [&](UInt) {
        if_(materials.coefficients->at(index.load()).kind.load() != material_tag(MaterialKind::Mix), [&] { break_(); });
        const auto node = materials.mixes->read(index.load());
        const auto amount = mix_amount(materials, node, surface);
        if_else(
            draw.load() < amount,
            [&] {
                index.store(node.second);
                draw.store(draw.load() / amount);
            },
            [&] {
                index.store(node.first);
                draw.store((draw.load() - amount) / (1.f - amount));
            });
        draw.store(clamp(draw.load(), 0.f, 0x1.fffffep-1f));
    });
    return index.load();
}
template <class Fallback>
inline Float material_spectral_value(const MaterialResources &materials, const Value<runes::uint2> &curve,
                                     const Wavelength &wavelength, Fallback &&fallback) {
    if (materials.spectral_knots.empty()) return fallback();
    const auto count = extract<1>(curve);
    Var<float> value;
    if_else(
        count != 0u,
        [&] { value = evaluate_spectral_curve(materials.spectral_knots, extract<0>(curve), count, wavelength); },
        [&] { value = fallback(); });
    return value.load();
}

inline BsdfParameters material_parameters(const MaterialResources &materials, U index, const Surface &surface,
                                          const SpectralContext *spectral = nullptr) {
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
            color.store(texture_value(materials.textures, bindings.color, surface));
        });
        if_(bindings.roughness.count != 0u, [&] {
            const auto source_roughness = extract<0>(texture_value(materials.textures, bindings.roughness, surface));
            const auto roughness = maximum(source_roughness, .001f);
            alpha.store(roughness);
            if_(bindings.remap_roughness, [&] { alpha.store(roughness * roughness); });
            const auto kind = coefficients.kind;
            if_(((kind == material_tag(MaterialKind::Conductor)) | (kind == material_tag(MaterialKind::Dielectric)) |
                 (kind == material_tag(MaterialKind::DielectricDiffuseTransmission)) |
                 (kind == material_tag(MaterialKind::Principled)) |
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
                    r.store(extract<0>(texture_value(materials.textures, program, surface)));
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
    std::optional<Value<sowilo::MaterialSpectra>> spectra;
    if (has_feature(materials.features, MaterialFeature::Principled)) {
        const auto source = materials.principled->read(index);
        result.principled = source.parameters;
        if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
            // One recorded texture evaluator serves every scalar control.
            if_(coefficients.kind == material_tag(MaterialKind::Principled), [&] {
                for_(0u, 10u, 1u, [&](UInt slot) {
                    Var<sowilo::TextureProgram> program;
                    if_(slot == 0u, [&] { program = source.metallic; });
                    if_(slot == 1u, [&] { program = source.specular_tint; });
                    if_(slot == 2u, [&] { program = source.anisotropy; });
                    if_(slot == 3u, [&] { program = source.clearcoat; });
                    if_(slot == 4u, [&] { program = source.clearcoat_gloss; });
                    if_(slot == 5u, [&] { program = source.sheen; });
                    if_(slot == 6u, [&] { program = source.sheen_tint; });
                    if_(slot == 7u, [&] { program = source.specular_transmission; });
                    if_(slot == 8u, [&] { program = source.diffuse_transmission; });
                    if_(slot == 9u, [&] { program = source.flatness; });
                    if_(program.count.load() != 0u, [&] {
                        const auto value = extract<0>(texture_value(materials.textures, program.load(), surface));
                        if_(slot == 0u, [&] { result.principled.metallic = value; });
                        if_(slot == 1u, [&] { result.principled.specular_tint = value; });
                        if_(slot == 2u, [&] { result.principled.anisotropy = value; });
                        if_(slot == 3u, [&] { result.principled.clearcoat = value; });
                        if_(slot == 4u, [&] { result.principled.clearcoat_gloss = value; });
                        if_(slot == 5u, [&] { result.principled.sheen = value; });
                        if_(slot == 6u, [&] { result.principled.sheen_tint = value; });
                        if_(slot == 7u, [&] { result.principled.specular_transmission = value; });
                        if_(slot == 8u, [&] { result.principled.diffuse_transmission = value; });
                        if_(slot == 9u, [&] { result.principled.flatness = value; });
                    });
                });
            });
        }
    }
    if (spectral) {
        spectra.emplace(materials.spectra->read(index));
        const auto kind = coefficients.kind;
        const auto wavelength = spectral->wavelength;
        const auto metal =
            (kind == material_tag(MaterialKind::Conductor)) | (kind == material_tag(MaterialKind::CoatedConductor));
        const auto optical_constants = metal & !spectra->conductor_reflectance;
        // Existing leaf callables accept three components. In spectral mode
        // those components all carry the same evaluated monochromatic value.
        if_else(
            optical_constants,
            [&] {
                result.color.store(splat(material_spectral_value(materials, spectra->eta, wavelength, [&] {
                    return coefficient(spectral->resources, color.load(), wavelength);
                })));
                result.absorption.store(splat(material_spectral_value(materials, spectra->k, wavelength, [&] {
                    return coefficient(spectral->resources, coefficients.absorption, wavelength);
                })));
            },
            [&] {
                const auto uses_reflectance = metal | (kind == material_tag(MaterialKind::Matte)) |
                                              (kind == material_tag(MaterialKind::Plastic)) |
                                              (kind == material_tag(MaterialKind::DiffuseTransmission)) |
                                              (kind == material_tag(MaterialKind::CoatedDiffuse));
                if_(uses_reflectance, [&] {
                    result.color.store(splat(material_spectral_value(materials, spectra->color, wavelength, [&] {
                        return reflectance(spectral->resources, color.load(), wavelength);
                    })));
                });
                if_(kind == material_tag(MaterialKind::Plastic), [&] {
                    result.absorption.store(
                        splat(coefficient(spectral->resources, coefficients.absorption, wavelength)));
                });
            });
        if_(spectra->dispersion != 0.f, [&] {
            const auto ratio = dielectric_d_line_nm / wavelength.nm;
            result.eta.store(coefficients.eta + spectra->dispersion * (ratio * ratio - 1.f));
        });
    }
    if (has_feature(materials.features, MaterialFeature::DiffuseTransmission))
        if_((result.kind.load() == material_tag(MaterialKind::DiffuseTransmission)) |
                (result.kind.load() == material_tag(MaterialKind::DielectricDiffuseTransmission)), [&] {
            const auto transmission = materials.transmission->read(index);
            Var<runes::float3> transmittance = transmission.color;
            if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
                if_(transmission.texture.count != 0u, [&] {
                    transmittance.store(texture_value(materials.textures, transmission.texture, surface));
                });
            }
            const auto factor = transmission.scale;
            if (spectral) {
                const auto value =
                    material_spectral_value(materials, spectra->transmittance, spectral->wavelength, [&] {
                        return reflectance(spectral->resources, transmittance.load(), spectral->wavelength);
                    });
                result.color.store(splat(minimum(factor * extract<0>(result.color.load()), 1.f)));
                result.transmittance.store(splat(minimum(factor * value, 1.f)));
                return;
            }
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
