#pragma once
#include "core/runes.hpp"
#include "scene/scene.hpp"
#include "scene/scene_feature.hpp"
#include "surface/bsdf.hpp"
#include "texture/checker_sampling.hpp"
#include "texture/gpu_images.hpp"
#include <limits>

namespace sowilo {

struct GpuMaterials {
    runes::Buffer<runes::float3> colors, checker_even, checker_odd;
    runes::Buffer<runes::float4> absorption_thickness, checker_transforms;
    runes::Buffer<runes::float2> alpha_eta;
    runes::Buffer<std::uint32_t> kinds, checker_indices;
    runes::Buffer<std::uint32_t> image_indices;
    GpuImages images;
    runes::Buffer<runes::uint4> texture_nodes, texture_roots;
    runes::Buffer<runes::uint4> mapping_roots; // Normal and bump {offset, count} pairs.
    runes::Buffer<runes::float4> transmission; // RGB transmittance, W diffuse scale.
    runes::Buffer<runes::uint2> transmission_roots;
    runes::Buffer<runes::float4> layer_albedo_phase;
    runes::Buffer<runes::float2> substrates; // Alpha, reflectance-to-eta/k flag.
    runes::Buffer<runes::float3> texture_values;
    runes::Buffer<std::uint32_t> roughness_remaps;
    // Per-instance compiled cutout programs as {instruction offset, node count};
    // count == 0 means the instance is always opaque.
    runes::Buffer<runes::uint2> alpha_roots;
    std::uint32_t features{};
    unsigned mix_depth{};
    runes::Buffer<runes::float2> axis_roughness;
    runes::Buffer<runes::uint4> axis_roots, mix_roots;
    runes::Buffer<float> mix_amounts;
};
[[nodiscard]] GpuMaterials upload_materials(const runes::Device &device, const HostScene &scene,
                                            StartupMetrics *metrics = nullptr);

} // namespace sowilo

namespace sowilo::gpu {
inline Float3 checker_color(const GpuMaterials &materials, U index, V2 uv, F footprint_u, F footprint_v) {
    const auto transform = materials.checker_transforms->read(index);
    const auto scale_u = extract<0>(transform), scale_v = extract<1>(transform);
    const auto mapped =
        make_float2(extract<0>(uv) * scale_u + extract<2>(transform), extract<1>(uv) * scale_v + extract<3>(transform));
    return checker(mapped, footprint_u * absolute(scale_u), footprint_v * absolute(scale_v),
                   materials.checker_even->read(index), materials.checker_odd->read(index));
}
inline Float3 texture_value(const GpuMaterials &materials, U offset, U count, V2 uv, F footprint_u, F footprint_v) {
    runes::Array<runes::float3, texture_program_capacity> values;
    for_(0u, count, 1u, [&](UInt slot) {
        const auto instruction = materials.texture_nodes->read(offset + slot);
        const auto op = extract<0>(instruction), a = extract<1>(instruction), b = extract<2>(instruction);
        const auto meta = extract<3>(instruction);
        Float3 value{runes::float3{}};
        if_(op == static_cast<std::uint32_t>(TextureOperation::Constant),
            [&] { value = materials.texture_values->read(offset + slot); });
        if (has_feature(materials.features, SceneFeature::Images))
            if_(op == static_cast<std::uint32_t>(TextureOperation::Image), [&] {
                const auto sample = image_sample(materials.images, a, uv, footprint_u, footprint_v);
                value = xyz(sample);
                if_((meta & (1u << texture_meta_scalar_bit)) != 0u, [&] {
                    Float scalar{extract<0>(sample)};
                    const auto channel = meta & texture_meta_channel_mask;
                    if_(channel == 1u, [&] { scalar = extract<1>(sample); });
                    if_(channel == 2u, [&] { scalar = extract<2>(sample); });
                    if_(channel == 3u, [&] {
                        scalar =
                            .2126f * extract<0>(sample) + .7152f * extract<1>(sample) + .0722f * extract<2>(sample);
                    });
                    if_(channel == 4u, [&] { scalar = extract<3>(sample); });
                    if_(channel == 5u,
                        [&] { scalar = (extract<0>(sample) + extract<1>(sample) + extract<2>(sample)) / 3.f; });
                    value = make_float3(scalar, scalar, scalar);
                });
            });
        if (has_feature(materials.features, SceneFeature::Checkers))
            if_(op == static_cast<std::uint32_t>(TextureOperation::Checker),
                [&] { value = checker_color(materials, a, uv, footprint_u, footprint_v); });
        if_(op == static_cast<std::uint32_t>(TextureOperation::Scale),
            [&] { value = values.read(a) * values.read(b); });
        if_(op == static_cast<std::uint32_t>(TextureOperation::Sqrt),
            [&] { value = splat(sqrt(extract<0>(values.read(a)))); });
        values.write(slot, value);
    });
    return values.read(count - 1u);
}
inline UInt resolve_material(const GpuMaterials &materials, U root, const Surface &surface, F random) {
    UInt index = root;
    if (!materials.mix_depth) return index;
    Float draw = random;
    for_(0u, materials.mix_depth, 1u, [&](UInt) {
        if_(materials.kinds->read(index) != static_cast<unsigned>(MaterialKind::Mix), [&] { break_(); });
        const auto node = materials.mix_roots->read(index);
        Float amount = materials.mix_amounts->read(index);
        if (has_feature(materials.features, SceneFeature::TextureGraph))
            if_(extract<3>(node) != 0u, [&] {
                amount = extract<0>(texture_value(materials, extract<2>(node), extract<3>(node), surface.uv,
                                                  surface.footprint_u, surface.footprint_v));
            });
        if_else(
            draw < amount,
            [&] {
                index = extract<1>(node);
                draw = draw / amount;
            },
            [&] {
                index = extract<0>(node);
                draw = (draw - amount) / (1.f - amount);
            });
        draw = clamp(draw, 0.f, 0x1.fffffep-1f);
    });
    return index;
}
inline BsdfParameters material_parameters(const GpuMaterials &materials, U index, const Surface &surface) {
    Float3 color = materials.colors->read(index);
    if (has_feature(materials.features, SceneFeature::Checkers)) {
        const auto checker_index = materials.checker_indices->read(index);
        if_(checker_index != ~0u, [&] {
            color = checker_color(materials, checker_index, surface.uv, surface.footprint_u, surface.footprint_v);
        });
    }
    if (has_feature(materials.features, SceneFeature::Images)) {
        const auto image_index = materials.image_indices->read(index);
        if_(image_index != ~0u, [&] {
            color = image_color(materials.images, image_index, surface.uv, surface.footprint_u, surface.footprint_v);
        });
    }
    const auto absorption = materials.absorption_thickness->read(index);
    const auto parameters = materials.alpha_eta->read(index);
    Float alpha{extract<0>(parameters)};
    if (has_feature(materials.features, SceneFeature::TextureGraph)) {
        const auto roots = materials.texture_roots->read(index);
        if_(extract<1>(roots) != 0u, [&] {
            color = texture_value(materials, extract<0>(roots), extract<1>(roots), surface.uv, surface.footprint_u,
                                  surface.footprint_v);
        });
        if_(extract<3>(roots) != 0u, [&] {
            const auto source_roughness = extract<0>(texture_value(
                materials, extract<2>(roots), extract<3>(roots), surface.uv, surface.footprint_u, surface.footprint_v));
            const auto roughness = maximum(source_roughness, .001f);
            alpha = roughness;
            if_(materials.roughness_remaps->read(index) != 0u, [&] { alpha = roughness * roughness; });
            const auto kind = materials.kinds->read(index);
            if_(((kind == 2u) | (kind == 3u) | (kind == 4u) | (kind == 6u)) & (source_roughness == 0.f),
                [&] { alpha = 0.f; });
        });
    }
    BsdfParameters result{materials.kinds->read(index), color, xyz(absorption), alpha, extract<1>(parameters),
                          extract<3>(absorption)};
    if (has_feature(materials.features, SceneFeature::Anisotropic)) {
        const auto axes = materials.axis_roughness->read(index);
        const auto roots = materials.axis_roots->read(index);
        auto axis = [&](F constant, U offset, U count) {
            Float a = alpha, r = constant;
            if (has_feature(materials.features, SceneFeature::TextureGraph))
                if_(count > 0u, [&] {
                    r = extract<0>(
                        texture_value(materials, offset, count, surface.uv, surface.footprint_u, surface.footprint_v));
                });
            if_(r >= 0.f, [&] {
                a = maximum(r, .001f);
                if_(materials.roughness_remaps->read(index) != 0u, [&] { a = a * a; });
                if_((r == 0.f) & (result.kind != 1u), [&] { a = 0.f; });
            });
            return a;
        };
        result.alpha = axis(extract<0>(axes), extract<0>(roots), extract<1>(roots));
        result.alpha_v = axis(extract<1>(axes), extract<2>(roots), extract<3>(roots));
        if_((result.alpha > 0.f) | (result.alpha_v > 0.f), [&] {
            result.alpha = maximum(result.alpha, 1e-6f);
            result.alpha_v = maximum(result.alpha_v, 1e-6f);
        });
    }
    if (materials.features & coating_features)
        if_((result.kind == 4u) | (result.kind == 6u), [&] {
            const auto layer = materials.layer_albedo_phase->read(index);
            result.layer_albedo = xyz(layer);
            result.phase_g = extract<3>(layer);
            if_(result.kind == 6u, [&] {
                const auto substrate = materials.substrates->read(index);
                result.substrate_alpha = extract<0>(substrate);
                if_(extract<1>(substrate) != 0.f, [&] {
                    auto k = [](F r) {
                        const auto value = clamp(r, 0.f, .9999f);
                        return 2.f * sqrt(value / (1.f - value));
                    };
                    result.absorption = make_float3(k(extract<0>(color)), k(extract<1>(color)), k(extract<2>(color)));
                    result.color = splat(Float{1.f});
                });
                result.color = scale(result.color, 1.f / result.eta);
                result.absorption = scale(result.absorption, 1.f / result.eta);
            });
        });
    if (has_feature(materials.features, SceneFeature::DiffuseTransmission))
        if_(result.kind == 5u, [&] {
            const auto transmission = materials.transmission->read(index);
            auto transmittance = xyz(transmission);
            if (has_feature(materials.features, SceneFeature::TextureGraph)) {
                const auto roots = materials.transmission_roots->read(index);
                if_(extract<1>(roots) != 0u, [&] {
                    transmittance = texture_value(materials, extract<0>(roots), extract<1>(roots), surface.uv,
                                                  surface.footprint_u, surface.footprint_v);
                });
            }
            const auto factor = extract<3>(transmission);
            auto scaled = [&](V3 v) {
                return make_float3(minimum(factor * extract<0>(v), 1.f), minimum(factor * extract<1>(v), 1.f),
                                   minimum(factor * extract<2>(v), 1.f));
            };
            result.color = scaled(color);
            result.transmittance = scaled(transmittance);
        });
    return result;
}
} // namespace sowilo::gpu
