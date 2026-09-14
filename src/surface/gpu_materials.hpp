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
    bool has_plastic{}, has_checkers{};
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
    for (const auto &material : scene.materials) {
        const auto where = "material '" + material.name + "'";
        valid(material.kind == MaterialKind::Matte || material.kind == MaterialKind::Plastic, where, "unsupported material kind");
        valid(reflectance(material.color), where, "color must be finite reflectance in [0,1]");
        valid(finite(material.absorption) && material.absorption.x >= 0.f && material.absorption.y >= 0.f &&
              material.absorption.z >= 0.f, where, "absorption must be finite and nonnegative");
        valid(std::isfinite(material.roughness) && material.roughness >= 0.f && material.roughness <= 1.f,
              where, "roughness must be finite and in [0,1]");
        valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
        valid(std::isfinite(material.thickness) && material.thickness >= 0.f, where, "thickness must be finite and nonnegative");
        valid(!material.checker_index || *material.checker_index < scene.checkers.size(), where, "checker index is out of range");
        const bool plastic = material.kind == MaterialKind::Plastic;
        const float roughness = std::max(material.roughness, .001f);
        result.has_plastic |= plastic;
        colors.push_back(to_runes(material.color));
        absorption_thickness.push_back({material.absorption.x, material.absorption.y, material.absorption.z, material.thickness});
        alpha_eta.push_back({material.remap_roughness ? roughness * roughness : roughness, material.ior});
        kinds.push_back(plastic ? 1u : 0u);
        checkers.push_back(material.checker_index.value_or(~0u));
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
    return result;
}
} // namespace sowilo

namespace sowilo::gpu {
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
    const auto absorption = materials.absorption_thickness->read(index);
    const auto parameters = materials.alpha_eta->read(index);
    return {materials.kinds->read(index), color, xyz(absorption), extract<0>(parameters),
        extract<1>(parameters), extract<3>(absorption)};
}
} // namespace sowilo::gpu
