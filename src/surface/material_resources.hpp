#pragma once
#include "core/shader.hpp"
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
    Var amount = mix.amount;
    if (has_feature(materials.features, MaterialFeature::TextureGraph))
        $if (mix.texture.count != 0u) {
            amount = texture_value(materials.textures, mix.texture, surface).x;
        };
    return amount;
}

inline UInt resolve_material(const MaterialResources &materials, UInt root, const Surface &surface, Float random) {
    Var index = root;
    if (!materials.mix_depth) return index;
    Var draw = random;
    $for (iteration, materials.mix_depth) {
        $if (materials.coefficients->at(index).kind.load() != material_tag(MaterialKind::Mix)) {
            $break;
        };
        const auto node = materials.mixes->read(index);
        const auto amount = mix_amount(materials, node, surface);
        $if (draw < amount) {
            index = node.second;
            draw /= amount;
        } $else {
            index = node.first;
            draw = (draw - amount) / (1.f - amount);
        };
        draw = clamp(draw, 0.f, 0x1.fffffep-1f);
    };
    return index;
}
template <class Fallback>
inline Float material_spectral_value(const MaterialResources &materials, const Value<runes::uint2> &curve,
                                     const Wavelength &wavelength, Fallback &&fallback) {
    if (materials.spectral_knots.empty()) return fallback();
    const auto count = curve.y;
    Var<float> value;
    $if (count != 0u) {
        value = evaluate_spectral_curve(materials.spectral_knots, curve.x, count, wavelength);
    } $else {
        value = fallback();
    };
    return value;
}

inline BsdfParameters material_parameters(const MaterialResources &materials, UInt index, const Surface &surface,
                                          const SpectralContext *spectral = nullptr) {
    const auto coefficients = materials.coefficients->read(index);
    const auto bindings = materials.bindings->read(index);
    Var color = coefficients.color;
    if (!materials.textures.checkers.empty()) {
        const auto checker_index = bindings.checker;
        $if (checker_index != ~0u) {
            color =
                checker_color(materials.textures, checker_index, surface.uv, surface.footprint_u, surface.footprint_v);
        };
    }
    if (!materials.textures.images.info.empty()) {
        const auto image_index = bindings.image;
        $if (image_index != ~0u) {
            color = image_color(materials.textures.images, image_index, surface.uv, surface.footprint_u,
                                surface.footprint_v);
        };
    }
    Var alpha = coefficients.alpha;
    if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
        $if (bindings.color.count != 0u) {
            color = texture_value(materials.textures, bindings.color, surface);
        };
        $if (bindings.roughness.count != 0u) {
            const auto source_roughness = texture_value(materials.textures, bindings.roughness, surface).x;
            const auto roughness = maximum(source_roughness, .001f);
            alpha = roughness;
            $if (bindings.remap_roughness) {
                alpha = roughness * roughness;
            };
            const auto kind = coefficients.kind;
            $if (all(any(kind == material_tag(MaterialKind::Conductor), kind == material_tag(MaterialKind::Dielectric),
                         kind == material_tag(MaterialKind::DielectricDiffuseTransmission),
                         kind == material_tag(MaterialKind::Principled),
                         kind == material_tag(MaterialKind::CoatedDiffuse),
                         kind == material_tag(MaterialKind::CoatedConductor)),
                     source_roughness == 0.f)) {
                alpha = 0.f;
            };
        };
    }
    Var<sowilo::BsdfParameters> result{coefficients.kind,     color, coefficients.absorption, alpha, coefficients.eta,
                                       coefficients.thickness};
    if (has_feature(materials.features, MaterialFeature::Anisotropic)) {
        const auto axes = materials.axes->read(index);
        auto axis = [&](Float constant, const TextureProgram &program) {
            Var a = def(alpha), r = constant;
            if (!materials.textures.instructions.empty())
                $if (program.count > 0u) {
                    r = texture_value(materials.textures, program, surface).x;
                };
            $if (r >= 0.f) {
                a = maximum(r, .001f);
                $if (bindings.remap_roughness) {
                    a *= a;
                };
                $if (all(r == 0.f, result.kind != material_tag(MaterialKind::Plastic))) {
                    a = 0.f;
                };
            };
            return def(a);
        };
        result.alpha = axis(axes.roughness.x, axes.u);
        result.alpha_v = axis(axes.roughness.y, axes.v);
        $if (any(result.alpha > 0.f, result.alpha_v > 0.f)) {
            result.alpha = maximum(result.alpha, 1e-6f);
            result.alpha_v = maximum(result.alpha_v, 1e-6f);
        };
    }
    std::optional<Value<sowilo::MaterialSpectra>> spectra;
    if (has_feature(materials.features, MaterialFeature::Principled)) {
        const auto source = materials.principled->read(index);
        result.principled = source.parameters;
        if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
            // One recorded texture evaluator serves every scalar control.
            $if (coefficients.kind == material_tag(MaterialKind::Principled)) {
                $for (slot, 10u) {
                    Var<sowilo::TextureProgram> program;
                    $if (slot == 0u) {
                        program = source.metallic;
                    };
                    $if (slot == 1u) {
                        program = source.specular_tint;
                    };
                    $if (slot == 2u) {
                        program = source.anisotropy;
                    };
                    $if (slot == 3u) {
                        program = source.clearcoat;
                    };
                    $if (slot == 4u) {
                        program = source.clearcoat_gloss;
                    };
                    $if (slot == 5u) {
                        program = source.sheen;
                    };
                    $if (slot == 6u) {
                        program = source.sheen_tint;
                    };
                    $if (slot == 7u) {
                        program = source.specular_transmission;
                    };
                    $if (slot == 8u) {
                        program = source.diffuse_transmission;
                    };
                    $if (slot == 9u) {
                        program = source.flatness;
                    };
                    $if (program.count != 0u) {
                        const auto value = texture_value(materials.textures, program, surface).x;
                        $if (slot == 0u) {
                            result.principled.metallic = value;
                        };
                        $if (slot == 1u) {
                            result.principled.specular_tint = value;
                        };
                        $if (slot == 2u) {
                            result.principled.anisotropy = value;
                        };
                        $if (slot == 3u) {
                            result.principled.clearcoat = value;
                        };
                        $if (slot == 4u) {
                            result.principled.clearcoat_gloss = value;
                        };
                        $if (slot == 5u) {
                            result.principled.sheen = value;
                        };
                        $if (slot == 6u) {
                            result.principled.sheen_tint = value;
                        };
                        $if (slot == 7u) {
                            result.principled.specular_transmission = value;
                        };
                        $if (slot == 8u) {
                            result.principled.diffuse_transmission = value;
                        };
                        $if (slot == 9u) {
                            result.principled.flatness = value;
                        };
                    };
                };
            };
        }
    }
    if (spectral) {
        spectra.emplace(materials.spectra->read(index));
        const auto kind = coefficients.kind;
        const auto wavelength = spectral->wavelength;
        const auto metal =
            any(kind == material_tag(MaterialKind::Conductor), kind == material_tag(MaterialKind::CoatedConductor));
        const auto optical_constants = all(metal, !spectra->conductor_reflectance);
        // Existing leaf callables accept three components. In spectral mode
        // those components all carry the same evaluated monochromatic value.
        $if (optical_constants) {
            result.color = Float3{material_spectral_value(materials, spectra->eta, wavelength, [&] {
                return coefficient(spectral->resources, color, wavelength);
            })};
            result.absorption = Float3{material_spectral_value(materials, spectra->k, wavelength, [&] {
                return coefficient(spectral->resources, coefficients.absorption, wavelength);
            })};
        } $else {
            const auto uses_reflectance =
                any(metal, kind == material_tag(MaterialKind::Matte), kind == material_tag(MaterialKind::Plastic),
                    kind == material_tag(MaterialKind::DiffuseTransmission),
                    kind == material_tag(MaterialKind::CoatedDiffuse));
            $if (uses_reflectance) {
                result.color = Float3{material_spectral_value(materials, spectra->color, wavelength, [&] {
                    return reflectance(spectral->resources, color, wavelength);
                })};
            };
            $if (kind == material_tag(MaterialKind::Plastic)) {
                result.absorption = Float3{coefficient(spectral->resources, coefficients.absorption, wavelength)};
            };
        };
        $if (spectra->dispersion != 0.f) {
            const auto ratio = dielectric_d_line_nm / wavelength.nm;
            result.eta = coefficients.eta + spectra->dispersion * (ratio * ratio - 1.f);
        };
    }
    if (has_feature(materials.features, MaterialFeature::DiffuseTransmission))
        $if (any(result.kind == material_tag(MaterialKind::DiffuseTransmission),
                 result.kind == material_tag(MaterialKind::DielectricDiffuseTransmission))) {
            const auto transmission = materials.transmission->read(index);
            Var transmittance = transmission.color;
            if (has_feature(materials.features, MaterialFeature::TextureGraph)) {
                $if (transmission.texture.count != 0u) {
                    transmittance = texture_value(materials.textures, transmission.texture, surface);
                };
            }
            const auto factor = transmission.scale;
            if (spectral) {
                const auto value =
                    material_spectral_value(materials, spectra->transmittance, spectral->wavelength, [&] {
                        return reflectance(spectral->resources, transmittance, spectral->wavelength);
                    });
                result.color = Float3{minimum(factor * result.color.x, 1.f)};
                result.transmittance = Float3{minimum(factor * value, 1.f)};
                return;
            }
            auto scaled = [&](Float3 v) {
                return make_float3(minimum(factor * v.x, 1.f), minimum(factor * v.y, 1.f), minimum(factor * v.z, 1.f));
            };
            result.color = scaled(color);
            result.transmittance = scaled(transmittance);
        };
    return result;
}
} // namespace sowilo::dsl
