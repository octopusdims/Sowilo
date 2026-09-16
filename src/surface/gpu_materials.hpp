#pragma once
#include "core/runes.hpp"
#include "scene/scene.hpp"
#include "surface/bsdf.hpp"
#include "texture/checker_sampling.hpp"
#include <limits>

namespace sowilo {
struct GpuMaterials {
    runes::Buffer<runes::float3> colors, checker_even, checker_odd;
    runes::Buffer<runes::float4> absorption_thickness, checker_transforms;
    runes::Buffer<runes::float2> alpha_eta;
    runes::Buffer<std::uint32_t> kinds, checker_indices;
    runes::Buffer<std::uint32_t> image_indices;
    runes::Buffer<runes::uint4> image_info;
    runes::Buffer<runes::float4> image_transforms;
    runes::Buffer<runes::float3> image_pixels;
    bool has_plastic{}, has_conductor{}, has_dielectric{}, has_checkers{}, has_images{};
};
inline GpuMaterials upload_materials(const runes::Device &device, const HostScene &scene) {
    auto valid = [](bool condition, const std::string &where, const char *message) {
        if (!condition) throw std::invalid_argument("GPU materials: " + where + ": " + message);
    };
    valid(!scene.materials.empty(), "scene", "materials must not be empty");
    valid(scene.materials.size() <= std::numeric_limits<std::uint32_t>::max() &&
          scene.checkers.size() <= std::numeric_limits<std::uint32_t>::max(), "scene", "material or checker count exceeds uint32 indexing");
    auto reflectance = [](Vec3 value) {
        return finite(value) && value.x >= 0.f && value.x <= 1.f && value.y >= 0.f && value.y <= 1.f &&
               value.z >= 0.f && value.z <= 1.f;
    };
    GpuMaterials result;
    std::vector<runes::float3> colors, even, odd;
    std::vector<runes::float4> absorption_thickness, transforms;
    std::vector<runes::float2> alpha_eta;
    std::vector<std::uint32_t> kinds, checkers;
    std::vector<std::uint32_t> images;
    for (const auto &material : scene.materials) {
        const auto where = "material '" + material.name + "'";
        valid(material.kind == MaterialKind::Matte || material.kind == MaterialKind::Plastic ||
              material.kind == MaterialKind::Conductor || material.kind == MaterialKind::Dielectric,
              where, "unsupported material kind");
        const bool conductor = material.kind == MaterialKind::Conductor;
        const bool dielectric = material.kind == MaterialKind::Dielectric;
        if (conductor) {
            valid(finite(material.eta) && material.eta.x > 0.f && material.eta.y > 0.f && material.eta.z > 0.f,
                  where, "conductor eta must be finite and positive");
            valid(finite(material.k) && material.k.x >= 0.f && material.k.y >= 0.f && material.k.z >= 0.f,
                  where, "conductor k must be finite and nonnegative");
            valid(material.roughness == 0.f, where, "only smooth conductors are supported");
            valid(!material.checker_index && !material.image_index, where, "conductor color textures are unsupported");
        } else if (dielectric) {
            valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
            valid(material.roughness == 0.f, where, "only smooth dielectrics are supported");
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
        valid(!(material.checker_index && material.image_index), where, "multiple color textures");
        const bool plastic = material.kind == MaterialKind::Plastic;
        result.has_plastic |= plastic;
        result.has_conductor |= conductor;
        result.has_dielectric |= dielectric;
        if (conductor) {
            colors.push_back(to_runes(material.eta));
            absorption_thickness.push_back({material.k.x, material.k.y, material.k.z, 0.f});
            alpha_eta.push_back({0.f, 1.f});
            kinds.push_back(2u);
        } else if (dielectric) {
            colors.push_back({});
            absorption_thickness.push_back({});
            alpha_eta.push_back({0.f, material.ior});
            kinds.push_back(3u);
        } else {
            const float roughness = std::max(material.roughness, .001f);
            colors.push_back(to_runes(material.color));
            absorption_thickness.push_back({material.absorption.x, material.absorption.y, material.absorption.z, material.thickness});
            alpha_eta.push_back({material.remap_roughness ? roughness * roughness : roughness, material.ior});
            kinds.push_back(plastic ? 1u : 0u);
        }
        checkers.push_back(material.checker_index.value_or(~0u));
        images.push_back(material.image_index.value_or(~0u));
    }
    result.has_checkers = !scene.checkers.empty();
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
    result.has_images = !scene.images.empty();
    if (result.has_images) {
        std::vector<runes::uint4> info;
        std::vector<runes::float4> uv_transforms;
        std::vector<runes::float3> pixels;
        for (const auto &texture : scene.images) {
            const auto &image = texture.image;
            valid(image.width && image.height && image.pixels.size() == std::uint64_t(image.width) * image.height,
                  texture.name, "invalid image dimensions");
            valid(image.pixels.size() <= std::numeric_limits<std::uint32_t>::max() - pixels.size(), texture.name, "image atlas too large");
            valid(std::isfinite(texture.uv_scale.x) && std::isfinite(texture.uv_scale.y) &&
                  std::isfinite(texture.uv_offset.x) && std::isfinite(texture.uv_offset.y), texture.name, "invalid image UV transform");
            info.push_back({image.width, image.height, static_cast<std::uint32_t>(pixels.size()), 0});
            uv_transforms.push_back({texture.uv_scale.x, texture.uv_scale.y, texture.uv_offset.x, texture.uv_offset.y});
            for (const auto &pixel : image.pixels) {
                valid(reflectance(pixel), texture.name, "image reflectance must be in [0,1]");
                pixels.push_back(to_runes(pixel));
            }
        }
        result.image_indices = check_gpu(device.create_buffer<std::uint32_t>(images));
        result.image_info = check_gpu(device.create_buffer<runes::uint4>(info));
        result.image_transforms = check_gpu(device.create_buffer<runes::float4>(uv_transforms));
        result.image_pixels = check_gpu(device.create_buffer<runes::float3>(pixels));
    }
    return result;
}
} // namespace sowilo

namespace sowilo::gpu {
// Repeat addressing, bilinear reconstruction. Image rows are top-down;
// PBRT UV coordinates put (0,0) at the bottom-left corner.
inline Float3 image_color(const GpuMaterials &materials, U index, V2 uv) {
    const auto info = materials.image_info->read(index);
    const auto transform = materials.image_transforms->read(index);
    const auto width = extract<0>(info), height = extract<1>(info), offset = extract<2>(info);
    const auto u = extract<0>(uv) * extract<0>(transform) + extract<2>(transform);
    const auto v = 1.f - (extract<1>(uv) * extract<1>(transform) + extract<3>(transform));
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
inline BsdfParameters material_parameters(const GpuMaterials &materials, U index, const Surface &surface) {
    Float3 color = materials.colors->read(index);
    if (materials.has_checkers) {
        const auto checker_index = materials.checker_indices->read(index);
        if_(checker_index != ~0u, [&] {
            const auto transform = materials.checker_transforms->read(checker_index);
            const auto scale_u = extract<0>(transform), scale_v = extract<1>(transform);
            const auto uv = make_float2(extract<0>(surface.uv) * scale_u + extract<2>(transform),
                extract<1>(surface.uv) * scale_v + extract<3>(transform));
            color = checker(uv, surface.footprint_u * absolute(scale_u), surface.footprint_v * absolute(scale_v),
                materials.checker_even->read(checker_index), materials.checker_odd->read(checker_index));
        });
    }
    if (materials.has_images) {
        const auto image_index = materials.image_indices->read(index);
        if_(image_index != ~0u, [&] { color = image_color(materials, image_index, surface.uv); });
    }
    const auto absorption = materials.absorption_thickness->read(index);
    const auto parameters = materials.alpha_eta->read(index);
    return {materials.kinds->read(index), color, xyz(absorption), extract<0>(parameters),
        extract<1>(parameters), extract<3>(absorption)};
}
} // namespace sowilo::gpu
