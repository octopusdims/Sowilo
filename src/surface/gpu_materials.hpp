#pragma once
#include "core/runes.hpp"
#include "scene/scene.hpp"
#include "scene/scene_feature.hpp"
#include "surface/bsdf.hpp"
#include "texture/checker_sampling.hpp"
#include "texture/mipmap.hpp"
#include "texture/ranges.hpp"
#include <limits>
#include <unordered_map>

namespace sowilo {

struct GpuMaterials {
    runes::Buffer<runes::float3> colors, checker_even, checker_odd;
    runes::Buffer<runes::float4> absorption_thickness, checker_transforms;
    runes::Buffer<runes::float2> alpha_eta;
    runes::Buffer<std::uint32_t> kinds, checker_indices;
    runes::Buffer<std::uint32_t> image_indices;
    // Views: {base width, base height, first level, level count}.
    // Shared mip levels: {width, height, pixel offset, unused}.
    runes::Buffer<runes::uint4> image_info, image_levels;
    runes::Buffer<runes::float4> image_transforms;
    runes::Buffer<runes::float4> image_pixels;
    runes::Buffer<runes::uint4> texture_nodes, texture_roots;
    runes::Buffer<runes::uint4> mapping_roots; // Normal and bump {offset, count} pairs.
    runes::Buffer<runes::float3> texture_values;
    runes::Buffer<std::uint32_t> roughness_remaps;
    // Per-instance compiled cutout programs as {instruction offset, node count};
    // count == 0 means the instance is always opaque.
    runes::Buffer<runes::uint2> alpha_roots;
    std::uint32_t features{};
};
inline GpuMaterials upload_materials(const runes::Device &device, const HostScene &scene) {
    auto valid = [](bool condition, const std::string &where, const char *message) {
        if (!condition) throw std::invalid_argument("GPU materials: " + where + ": " + message);
    };
    valid(!scene.materials.empty(), "scene", "materials must not be empty");
    valid(scene.materials.size() <= std::numeric_limits<std::uint32_t>::max() &&
          scene.checkers.size() <= std::numeric_limits<std::uint32_t>::max() &&
          scene.images.size() <= std::numeric_limits<std::uint32_t>::max(), "scene", "resource count exceeds uint32 indexing");
    auto reflectance = [](Vec3 value) {
        return finite(value) && value.x >= 0.f && value.x <= 1.f && value.y >= 0.f && value.y <= 1.f &&
               value.z >= 0.f && value.z <= 1.f;
    };
    GpuMaterials result;
    auto image_resource = [&](std::uint32_t i) { return image_pixel_owner(scene.images, i); };
    for (std::uint32_t i = 0; i < scene.images.size(); ++i) (void)image_resource(i);
    const auto topology = texture_topology(scene.textures, scene.images.size(), scene.checkers.size());
    const auto bounds = texture_ranges(scene.textures, topology, scene.images, scene.checkers);
    std::vector<runes::uint4> program_nodes, roots, mapping_roots;
    std::vector<runes::float3> program_values;
    std::vector<std::uint32_t> remaps;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> programs;
    auto compile_texture = [&](std::uint32_t root, TextureValue type, const std::string &where, bool bounded = true) {
        valid(root < scene.textures.size(), where, "texture root index is out of range");
        valid(scene.textures[root].value_type == type, where, "texture root has the wrong value type");
        valid(!bounded || reflectance(bounds[root].upper), where, "texture root must stay in [0,1]");
        if (programs.contains(root)) return programs.at(root);
        const auto program = texture_program(scene.textures, topology, root);
        valid(program_nodes.size() <= std::numeric_limits<std::uint32_t>::max() - program.size(), where, "too many texture instructions");
        const auto range = std::pair{static_cast<std::uint32_t>(program_nodes.size()),
                                     static_cast<std::uint32_t>(program.size())};
        std::unordered_map<std::uint32_t, std::uint32_t> slots;
        for (const auto i : program) {
            const auto &node = scene.textures[i];
            auto a = node.first, b = node.second;
            if (node.operation == TextureOperation::Scale) { a = slots.at(a); b = slots.at(b); }
            slots.emplace(i, static_cast<std::uint32_t>(slots.size()));
            program_nodes.push_back({static_cast<std::uint32_t>(node.operation), a, b,
                texture_meta(node.channel, node.value_type == TextureValue::Float)});
            program_values.push_back(to_runes(node.value));
        }
        programs.emplace(root, range);
        return range;
    };
    std::vector<runes::float3> colors, even, odd;
    std::vector<runes::float4> absorption_thickness, transforms;
    std::vector<runes::float2> alpha_eta;
    std::vector<std::uint32_t> kinds, checkers;
    std::vector<std::uint32_t> images;
    for (const auto &material : scene.materials) {
        const auto where = "material '" + material.name + "'";
        valid(material.kind == MaterialKind::Matte || material.kind == MaterialKind::Plastic ||
              material.kind == MaterialKind::Conductor || material.kind == MaterialKind::Dielectric ||
              material.kind == MaterialKind::CoatedDiffuse,
              where, "unsupported material kind");
        const bool conductor = material.kind == MaterialKind::Conductor;
        const bool dielectric = material.kind == MaterialKind::Dielectric;
        const bool coated = material.kind == MaterialKind::CoatedDiffuse;
        if (conductor) {
            valid(finite(material.eta) && material.eta.x > 0.f && material.eta.y > 0.f && material.eta.z > 0.f,
                  where, "conductor eta must be finite and positive");
            valid(finite(material.k) && material.k.x >= 0.f && material.k.y >= 0.f && material.k.z >= 0.f,
                  where, "conductor k must be finite and nonnegative");
            valid(std::isfinite(material.roughness) && material.roughness >= 0.f && material.roughness <= 1.f,
                  where, "roughness must be finite and in [0,1]");
            valid(!material.checker_index && !material.image_index, where, "conductor color textures are unsupported");
        } else if (dielectric) {
            valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
            valid(std::isfinite(material.roughness) && material.roughness >= 0.f && material.roughness <= 1.f,
                  where, "roughness must be finite and in [0,1]");
            valid(!material.checker_index && !material.image_index, where, "dielectric color textures are unsupported");
        } else {
            valid(reflectance(material.color), where, "color must be finite reflectance in [0,1]");
            valid(finite(material.absorption) && material.absorption.x >= 0.f && material.absorption.y >= 0.f &&
                  material.absorption.z >= 0.f, where, "absorption must be finite and nonnegative");
            valid(std::isfinite(material.roughness) && material.roughness >= 0.f && material.roughness <= 1.f,
                  where, "roughness must be finite and in [0,1]");
            valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
            valid(std::isfinite(material.thickness) && material.thickness >= 0.f, where, "thickness must be finite and nonnegative");
        }
        valid(!material.checker_index || *material.checker_index < scene.checkers.size(), where, "checker index is out of range");
        valid(!material.image_index || *material.image_index < scene.images.size(), where, "image index is out of range");
        valid(!(material.checker_index && material.image_index) &&
              !(material.color_texture && (material.checker_index || material.image_index)), where, "multiple color textures");
        std::pair<std::uint32_t, std::uint32_t> color_program{}, roughness_program{};
        if (material.color_texture) {
            valid(!conductor && !dielectric, where, "delta material color textures are unsupported");
            color_program = compile_texture(material.color_texture->index, TextureValue::Color, where);
        }
        if (material.roughness_texture) {
            roughness_program = compile_texture(material.roughness_texture->index, TextureValue::Float, where);
        }
        if (material.alpha_texture)
            (void)compile_texture(material.alpha_texture->index, TextureValue::Float, where);
        valid(!(material.normal_texture && material.bump_texture), where, "choose either normal_texture or bump_texture");
        std::pair<std::uint32_t, std::uint32_t> normal_program{}, bump_program{};
        if (material.normal_texture) normal_program = compile_texture(material.normal_texture->index, TextureValue::Color, where);
        if (material.bump_texture) bump_program = compile_texture(material.bump_texture->index, TextureValue::Float, where, false);
        mapping_roots.push_back({normal_program.first, normal_program.second, bump_program.first, bump_program.second});
        if (material.normal_texture || material.bump_texture)
            result.features |= static_cast<std::uint32_t>(SceneFeature::SurfaceMapping);
        roots.push_back({color_program.first, color_program.second, roughness_program.first, roughness_program.second});
        remaps.push_back(material.remap_roughness ? 1u : 0u);
        if (coated && material.ior != 1.f) {
            const auto r = material.roughness;
            const auto min_alpha = material.roughness_texture ?
                minimum_texture_alpha(bounds[material.roughness_texture->index], material.remap_roughness) :
                (material.remap_roughness ? r*r : r);
            valid(min_alpha >= .001f, where, "coateddiffuse requires mapped alpha >= 0.001");
        }
        const bool plastic = material.kind == MaterialKind::Plastic;
        result.features |= plastic ? static_cast<std::uint32_t>(SceneFeature::Plastic) : 0u;
        result.features |= conductor ? static_cast<std::uint32_t>(SceneFeature::Conductor) : 0u;
        result.features |= dielectric ? static_cast<std::uint32_t>(SceneFeature::Dielectric) : 0u;
        result.features |= coated ? static_cast<std::uint32_t>(SceneFeature::CoatedDiffuse) : 0u;
        if (conductor) {
            colors.push_back(to_runes(material.eta));
            absorption_thickness.push_back({material.k.x, material.k.y, material.k.z, 0.f});
            const auto r = material.roughness == 0.f ? 0.f : std::max(material.roughness, .001f);
            alpha_eta.push_back({material.remap_roughness ? r * r : r, 1.f});
            kinds.push_back(2u);
        } else if (dielectric) {
            colors.push_back({});
            absorption_thickness.push_back({});
            const auto r = material.roughness == 0.f ? 0.f : std::max(material.roughness, .001f);
            alpha_eta.push_back({material.remap_roughness ? r * r : r, material.ior});
            kinds.push_back(3u);
        } else {
            const float roughness = std::max(material.roughness, .001f);
            colors.push_back(to_runes(material.color));
            absorption_thickness.push_back({material.absorption.x, material.absorption.y, material.absorption.z, material.thickness});
            alpha_eta.push_back({material.remap_roughness ? roughness * roughness : roughness, material.ior});
            kinds.push_back(coated ? 4u : plastic ? 1u : 0u);
        }
        checkers.push_back(material.checker_index.value_or(~0u));
        images.push_back(material.image_index.value_or(~0u));
    }
    result.features |= scene.checkers.empty() ? 0u : static_cast<std::uint32_t>(SceneFeature::Checkers);
    for (const auto &checker : scene.checkers) {
        const auto where = "checker '" + checker.name + "'";
        valid(reflectance(checker.even) && reflectance(checker.odd), where, "colors must be finite reflectances in [0,1]");
        valid(std::isfinite(checker.uv_scale.x) && std::isfinite(checker.uv_scale.y) &&
              std::isfinite(checker.uv_offset.x) && std::isfinite(checker.uv_offset.y), where, "UV scale and offset must be finite");
        even.push_back(to_runes(checker.even)); odd.push_back(to_runes(checker.odd));
        transforms.push_back({checker.uv_scale.x, checker.uv_scale.y, checker.uv_offset.x, checker.uv_offset.y});
    }
    if (even.empty()) { even.push_back({}); odd.push_back({}); transforms.push_back({1, 1, 0, 0}); }
    result.colors = check_gpu(device.create_buffer<runes::float3>(colors));
    result.absorption_thickness = check_gpu(device.create_buffer<runes::float4>(absorption_thickness));
    result.alpha_eta = check_gpu(device.create_buffer<runes::float2>(alpha_eta));
    result.kinds = check_gpu(device.create_buffer<std::uint32_t>(kinds));
    result.checker_indices = check_gpu(device.create_buffer<std::uint32_t>(checkers));
    result.checker_even = check_gpu(device.create_buffer<runes::float3>(even));
    result.checker_odd = check_gpu(device.create_buffer<runes::float3>(odd));
    result.checker_transforms = check_gpu(device.create_buffer<runes::float4>(transforms));
    const bool has_images = !scene.images.empty();
    result.features |= has_images ? static_cast<std::uint32_t>(SceneFeature::Images) : 0u;
    if (has_images) {
        std::vector<runes::uint4> info, levels;
        std::vector<runes::float4> uv_transforms;
        std::vector<runes::float4> pixels;
        std::unordered_map<std::uint32_t, runes::uint4> records;
        for (std::uint32_t i = 0; i < scene.images.size(); ++i) {
            const auto owner = image_resource(i);
            if (records.contains(owner)) continue;
            const auto &name = scene.images[owner].name;
            const auto &image = scene.images[owner].image;
            valid(image.width && image.height && image.pixels.size() == std::uint64_t(image.width) * image.height,
                  name, "invalid image dimensions");
            const auto &alpha = scene.images[owner].alpha;
            valid(alpha.empty() || alpha.size() == image.pixels.size(), name, "image alpha dimensions do not match");
            RgbaPixels source{image.width, image.height, std::vector<float>(image.pixels.size() * 4)};
            for (std::size_t p = 0; p < image.pixels.size(); ++p) {
                valid(reflectance(image.pixels[p]), name, "image reflectance must be in [0,1]");
                valid(alpha.empty() || (std::isfinite(alpha[p]) && alpha[p] >= 0.f && alpha[p] <= 1.f),
                      name, "image alpha must be in [0,1]");
                source.pixels[4 * p] = image.pixels[p].x;
                source.pixels[4 * p + 1] = image.pixels[p].y;
                source.pixels[4 * p + 2] = image.pixels[p].z;
                source.pixels[4 * p + 3] = alpha.empty() ? 1.f : alpha[p];
            }
            const auto chain = build_mip_chain(std::move(source));
            valid(levels.size() <= std::numeric_limits<std::uint32_t>::max() - chain.size(), name, "too many mip levels");
            const runes::uint4 record{image.width, image.height, static_cast<std::uint32_t>(levels.size()),
                                     static_cast<std::uint32_t>(chain.size())};
            for (const auto &mip : chain) {
                valid(mip.pixels.size() / 4 <= std::numeric_limits<std::uint32_t>::max() - pixels.size(),
                      name, "image atlas too large");
                levels.push_back({mip.width, mip.height, static_cast<std::uint32_t>(pixels.size()), 0u});
                for (std::size_t q = 0; q < mip.pixels.size(); q += 4)
                    pixels.push_back({mip.pixels[q], mip.pixels[q + 1], mip.pixels[q + 2], mip.pixels[q + 3]});
            }
            records.emplace(owner, record);
        }
        for (std::uint32_t i = 0; i < scene.images.size(); ++i) {
            const auto &texture = scene.images[i];
            valid(std::isfinite(texture.uv_scale.x) && std::isfinite(texture.uv_scale.y) &&
                  std::isfinite(texture.uv_offset.x) && std::isfinite(texture.uv_offset.y), texture.name, "invalid image UV transform");
            const auto &record = records.at(image_resource(i));
            info.push_back(record);
            uv_transforms.push_back({texture.uv_scale.x, texture.uv_scale.y, texture.uv_offset.x, texture.uv_offset.y});
        }
        result.image_indices = check_gpu(device.create_buffer<std::uint32_t>(images));
        result.image_info = check_gpu(device.create_buffer<runes::uint4>(info));
        result.image_levels = check_gpu(device.create_buffer<runes::uint4>(levels));
        result.image_transforms = check_gpu(device.create_buffer<runes::float4>(uv_transforms));
        result.image_pixels = check_gpu(device.create_buffer<runes::float4>(pixels));
    }
    // Per-instance cutout programs compile into the same instruction stream as
    // material color/roughness graphs, so they must be built before the shared
    // graph buffers are sized and uploaded below.
    std::vector<runes::uint2> alpha_roots;
    for (const auto &instance : scene.instances) {
        const auto where = "instance '" + instance.name + "'";
        valid(instance.material_index < scene.materials.size(), where, "material index is out of range");
        const auto &fallback = scene.materials[instance.material_index].alpha_texture;
        const auto chosen = instance.alpha_texture ? instance.alpha_texture : fallback;
        std::pair<std::uint32_t, std::uint32_t> program{};
        if (chosen) {
            program = compile_texture(chosen->index, TextureValue::Float, where);
            valid(!instance.emitter_index || bounds[chosen->index].lower.x == 1.f,
                  where, "cutout area emitters are unsupported");
        }
        alpha_roots.push_back({program.first, program.second});
        result.features |= program.second != 0u ? static_cast<std::uint32_t>(SceneFeature::Cutouts) : 0u;
    }
    const bool has_texture_graph = !program_nodes.empty();
    result.features |= has_texture_graph ? static_cast<std::uint32_t>(SceneFeature::TextureGraph) : 0u;
    if (has_texture_graph) {
        result.texture_nodes = check_gpu(device.create_buffer<runes::uint4>(program_nodes));
        result.texture_values = check_gpu(device.create_buffer<runes::float3>(program_values));
        result.texture_roots = check_gpu(device.create_buffer<runes::uint4>(roots));
        result.roughness_remaps = check_gpu(device.create_buffer<std::uint32_t>(remaps));
    }
    if (has_feature(result.features, SceneFeature::Cutouts))
        result.alpha_roots = check_gpu(device.create_buffer<runes::uint2>(alpha_roots));
    if (has_feature(result.features, SceneFeature::SurfaceMapping))
        result.mapping_roots = check_gpu(device.create_buffer<runes::uint4>(mapping_roots));
    return result;
}
} // namespace sowilo

namespace sowilo::gpu {
// Repeat addressing, bilinear reconstruction, trilinear across the mip chain.
// Image rows are top-down; PBRT UV coordinates put (0,0) at the bottom-left
// corner. The ray-cone footprints select the LOD: a footprint of one source
// texel lands on level 0, doubling per level.
inline Float4 image_level_sample(const GpuMaterials &materials, UInt offset,
                                 UInt width, UInt height, F u, F v) {
    const auto x = (u - floor(u)) * cast<float>(width) - .5f;
    const auto y = (v - floor(v)) * cast<float>(height) - .5f;
    const auto fx = x - floor(x), fy = y - floor(y);
    const auto x0 = cast<std::uint32_t>(floor(x) + cast<float>(width)) % width;
    const auto y0 = cast<std::uint32_t>(floor(y) + cast<float>(height)) % height;
    const auto x1 = (x0 + 1u) % width, y1 = (y0 + 1u) % height;
    const auto a = materials.image_pixels->read(offset + y0 * width + x0);
    const auto b = materials.image_pixels->read(offset + y0 * width + x1);
    const auto c = materials.image_pixels->read(offset + y1 * width + x0);
    const auto d = materials.image_pixels->read(offset + y1 * width + x1);
    return scale(scale(a, 1.f - fx) + scale(b, fx), 1.f - fy) + scale(scale(c, 1.f - fx) + scale(d, fx), fy);
}
inline Float4 image_sample(const GpuMaterials &materials, U index, V2 uv, F footprint_u, F footprint_v) {
    const auto info = materials.image_info->read(index);
    const auto transform = materials.image_transforms->read(index);
    const auto width = extract<0>(info), height = extract<1>(info);
    const auto mip_count = extract<3>(info);
    const auto u = extract<0>(uv) * extract<0>(transform) + extract<2>(transform);
    const auto v = 1.f - (extract<1>(uv) * extract<1>(transform) + extract<3>(transform));
    const auto texel_u = maximum(footprint_u * absolute(extract<0>(transform)) * cast<float>(width), 1.f);
    const auto texel_v = maximum(footprint_v * absolute(extract<1>(transform)) * cast<float>(height), 1.f);
    const auto lod = clamp(log2(maximum(texel_u, texel_v)), 0.f, cast<float>(mip_count - 1u));
    const auto lod0 = floor(lod);
    const auto level0 = cast<std::uint32_t>(lod0);
    const auto level1 = cast<std::uint32_t>(minimum(lod0 + 1.f, cast<float>(mip_count - 1u)));
    const auto first = extract<2>(info);
    const auto a = materials.image_levels->read(first + level0);
    const auto b = materials.image_levels->read(first + level1);
    const auto sample0 = image_level_sample(materials, extract<2>(a), extract<0>(a), extract<1>(a), u, v);
    const auto sample1 = image_level_sample(materials, extract<2>(b), extract<0>(b), extract<1>(b), u, v);
    return scale(sample0, 1.f - (lod - lod0)) + scale(sample1, lod - lod0);
}
inline Float3 image_color(const GpuMaterials &materials, U index, V2 uv, F footprint_u, F footprint_v) {
    return xyz(image_sample(materials, index, uv, footprint_u, footprint_v));
}
inline Float3 checker_color(const GpuMaterials &materials, U index, V2 uv, F footprint_u, F footprint_v) {
    const auto transform = materials.checker_transforms->read(index);
    const auto scale_u = extract<0>(transform), scale_v = extract<1>(transform);
    const auto mapped = make_float2(extract<0>(uv) * scale_u + extract<2>(transform),
        extract<1>(uv) * scale_v + extract<3>(transform));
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
        if_(op == static_cast<std::uint32_t>(TextureOperation::Constant), [&] {
            value = materials.texture_values->read(offset + slot);
        });
        if (has_feature(materials.features, SceneFeature::Images))
            if_(op == static_cast<std::uint32_t>(TextureOperation::Image), [&] {
            const auto sample = image_sample(materials, a, uv, footprint_u, footprint_v);
            value = xyz(sample);
            if_((meta & (1u << texture_meta_scalar_bit)) != 0u, [&] {
                Float scalar{extract<0>(sample)};
                const auto channel = meta & texture_meta_channel_mask;
                if_(channel == 1u, [&] { scalar = extract<1>(sample); });
                if_(channel == 2u, [&] { scalar = extract<2>(sample); });
                if_(channel == 3u, [&] {
                    scalar = .2126f * extract<0>(sample) + .7152f * extract<1>(sample) + .0722f * extract<2>(sample);
                });
                if_(channel == 4u, [&] { scalar = extract<3>(sample); });
                value = make_float3(scalar, scalar, scalar);
            });
        });
        if (has_feature(materials.features, SceneFeature::Checkers))
            if_(op == static_cast<std::uint32_t>(TextureOperation::Checker), [&] {
            value = checker_color(materials, a, uv, footprint_u, footprint_v);
        });
        if_(op == static_cast<std::uint32_t>(TextureOperation::Scale), [&] { value = values.read(a) * values.read(b); });
        values.write(slot, value);
    });
    return values.read(count - 1u);
}
inline BsdfParameters material_parameters(const GpuMaterials &materials, U index, const Surface &surface) {
    Float3 color = materials.colors->read(index);
    if (has_feature(materials.features, SceneFeature::Checkers)) {
        const auto checker_index = materials.checker_indices->read(index);
        if_(checker_index != ~0u, [&] { color = checker_color(materials, checker_index, surface.uv,
            surface.footprint_u, surface.footprint_v); });
    }
    if (has_feature(materials.features, SceneFeature::Images)) {
        const auto image_index = materials.image_indices->read(index);
        if_(image_index != ~0u, [&] { color = image_color(materials, image_index, surface.uv,
            surface.footprint_u, surface.footprint_v); });
    }
    const auto absorption = materials.absorption_thickness->read(index);
    const auto parameters = materials.alpha_eta->read(index);
    Float alpha{extract<0>(parameters)};
    if (has_feature(materials.features, SceneFeature::TextureGraph)) {
        const auto roots = materials.texture_roots->read(index);
        if_(extract<1>(roots) != 0u, [&] {
            color = texture_value(materials, extract<0>(roots), extract<1>(roots),
                surface.uv, surface.footprint_u, surface.footprint_v);
        });
        if_(extract<3>(roots) != 0u, [&] {
            const auto source_roughness = extract<0>(texture_value(materials, extract<2>(roots),
                extract<3>(roots), surface.uv, surface.footprint_u, surface.footprint_v));
            const auto roughness = maximum(source_roughness, .001f);
            alpha = roughness;
            if_(materials.roughness_remaps->read(index) != 0u, [&] { alpha = roughness * roughness; });
            const auto kind = materials.kinds->read(index);
            if_(((kind == 2u) | (kind == 3u)) & (source_roughness == 0.f), [&] { alpha = 0.f; });
        });
    }
    return {materials.kinds->read(index), color, xyz(absorption), alpha,
        extract<1>(parameters), extract<3>(absorption)};
}
} // namespace sowilo::gpu
