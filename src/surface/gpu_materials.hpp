#pragma once
#include "core/runes.hpp"
#include "scene/scene.hpp"
#include "scene/scene_feature.hpp"
#include "surface/bsdf.hpp"
#include "texture/checker_sampling.hpp"
#include "texture/gpu_images.hpp"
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
inline GpuMaterials upload_materials(const runes::Device &device, const HostScene &scene, StartupMetrics *metrics = nullptr) {
    StartupTimer total{metrics,"materials_prepare"};
    auto valid = [](bool condition, const std::string &where, const char *message) {
        if (!condition) throw std::invalid_argument("GPU materials: " + where + ": " + message);
    };
    if (scene.materials.empty() && scene.instances.empty() && !scene.volumes.empty()) return {};
    valid(!scene.materials.empty(), "scene", "materials must not be empty");
    valid(scene.materials.size() <= std::numeric_limits<std::uint32_t>::max() &&
          scene.checkers.size() <= std::numeric_limits<std::uint32_t>::max() &&
          scene.images.size() <= std::numeric_limits<std::uint32_t>::max(), "scene", "resource count exceeds uint32 indexing");
    auto reflectance = [](Vec3 value) {
        return finite(value) && value.x >= 0.f && value.x <= 1.f && value.y >= 0.f && value.y <= 1.f &&
               value.z >= 0.f && value.z <= 1.f;
    };
    GpuMaterials result;
    result.mix_depth = validate_material_graph(scene.materials);
    if (result.mix_depth) result.features |= static_cast<std::uint32_t>(SceneFeature::Mix);
    auto image_resource = [&](std::uint32_t i) { return image_pixel_owner(scene.images, i); };
    for (std::uint32_t i = 0; i < scene.images.size(); ++i) (void)image_resource(i);
    const auto statistics = prepare_image_statistics(scene.images,metrics);
    StartupTimer graph{metrics,"texture_graph_prepare"};
    const auto topology = texture_topology(scene.textures, scene.images.size(), scene.checkers.size());
    const auto bounds = texture_ranges(scene.textures, topology, scene.images, scene.checkers,statistics);
    graph.finish();
    std::vector<runes::uint4> program_nodes, roots, mapping_roots;
    std::vector<runes::uint2> transmission_roots;
    std::vector<runes::float4> transmission;
    std::vector<runes::float4> layer_albedo_phase;
    std::vector<runes::float2> substrates;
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
            else if (node.operation == TextureOperation::Sqrt) a = slots.at(a);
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
    std::vector<runes::float2> axis_roughness;
    std::vector<runes::uint4> axis_roots, mix_roots;
    std::vector<float> mix_amounts;
    for (const auto &material : scene.materials) {
        const auto where = "material '" + material.name + "'";
        valid(material.kind == MaterialKind::Matte || material.kind == MaterialKind::Plastic ||
              material.kind == MaterialKind::Conductor || material.kind == MaterialKind::Dielectric ||
              material.kind == MaterialKind::CoatedDiffuse || material.kind == MaterialKind::DiffuseTransmission ||
              material.kind == MaterialKind::CoatedConductor || material.kind == MaterialKind::Interface ||
              material.kind == MaterialKind::ThinDielectric || material.kind == MaterialKind::Mix,
              where, "unsupported material kind");
        const bool conductor = material.kind == MaterialKind::Conductor;
        const bool thin = material.kind == MaterialKind::ThinDielectric;
        const bool dielectric = material.kind == MaterialKind::Dielectric || thin;
        if (thin) result.features |= static_cast<std::uint32_t>(SceneFeature::ThinDielectric);
        const bool anisotropic = material.u_roughness || material.v_roughness || material.u_roughness_texture || material.v_roughness_texture;
        valid(!anisotropic || material.kind == MaterialKind::Plastic || material.kind == MaterialKind::Conductor ||
            material.kind == MaterialKind::Dielectric,where,"axis roughness requires plastic, conductor or dielectric");
        if (anisotropic) result.features |= static_cast<std::uint32_t>(SceneFeature::Anisotropic);
        for (auto value : {material.u_roughness,material.v_roughness})
            valid(!value || (std::isfinite(*value) && *value >= 0 && *value <= 1),where,"axis roughness must be in [0,1]");
        axis_roughness.push_back({material.u_roughness.value_or(-1.f),material.v_roughness.value_or(-1.f)});
        std::pair<std::uint32_t,std::uint32_t> up{},vp{},mp{};
        if (material.u_roughness_texture) up = compile_texture(material.u_roughness_texture->index,TextureValue::Float,where);
        if (material.v_roughness_texture) vp = compile_texture(material.v_roughness_texture->index,TextureValue::Float,where);
        if (material.mix_texture) mp = compile_texture(material.mix_texture->index,TextureValue::Float,where);
        axis_roots.push_back({up.first,up.second,vp.first,vp.second});
        mix_roots.push_back({material.first_material,material.second_material,mp.first,mp.second});
        mix_amounts.push_back(material.mix_amount);
        const bool coated_conductor = material.kind == MaterialKind::CoatedConductor;
        const bool metal = conductor || coated_conductor;
        const bool coated = material.kind == MaterialKind::CoatedDiffuse || coated_conductor;
        const bool diffuse_transmission = material.kind == MaterialKind::DiffuseTransmission;
        valid(std::isfinite(material.roughness) && material.roughness >= 0.f && material.roughness <= 1.f,
              where, "roughness must be finite and in [0,1]");
        valid(coated_conductor || !material.conductor_reflectance,where,"reflectance parameter requires coated conductor");
        if (coated) {
            valid(reflectance(material.layer_albedo),where,"layer albedo must be finite and in [0,1]");
            valid(std::isfinite(material.phase_g) && std::abs(material.phase_g) <= 1.f,where,"phase g must be in [-1,1]");
            valid(std::isfinite(material.ior) && material.ior > 0.f,where,"IOR must be finite and positive");
            valid(std::isfinite(material.thickness) && material.thickness >= 0.f,where,"thickness must be finite and nonnegative");
            result.features |= std::max({material.layer_albedo.x,material.layer_albedo.y,material.layer_albedo.z}) > 0.f ?
                static_cast<std::uint32_t>(SceneFeature::LayerScattering) : 0u;
        }
        if (coated_conductor) {
            valid(std::isfinite(material.substrate_roughness) && material.substrate_roughness > 0.f && material.substrate_roughness <= 1.f,
                  where,"coated conductor requires a rough substrate in (0,1]");
            valid(!material.conductor_reflectance || reflectance(material.color),where,"conductor reflectance must stay in [0,1]");
        }
        valid(diffuse_transmission || !material.transmittance_texture, where, "transmittance requires diffuse transmission");
        if (diffuse_transmission) {
            valid(reflectance(material.transmittance), where, "transmittance must be finite and in [0,1]");
            valid(std::isfinite(material.diffuse_scale) && material.diffuse_scale >= 0.f, where, "diffuse scale must be finite and nonnegative");
        }
        if (metal) {
            valid(finite(material.eta) && material.eta.x > 0.f && material.eta.y > 0.f && material.eta.z > 0.f,
                  where, "conductor eta must be finite and positive");
            valid(finite(material.k) && material.k.x >= 0.f && material.k.y >= 0.f && material.k.z >= 0.f,
                  where, "conductor k must be finite and nonnegative");
            valid(material.conductor_reflectance || (!material.checker_index && !material.image_index), where, "conductor color textures are unsupported");
        } else if (dielectric) {
            valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
            valid(!material.checker_index && !material.image_index, where, "dielectric color textures are unsupported");
        } else {
            valid(reflectance(material.color), where, "color must be finite reflectance in [0,1]");
            valid(finite(material.absorption) && material.absorption.x >= 0.f && material.absorption.y >= 0.f &&
                  material.absorption.z >= 0.f, where, "absorption must be finite and nonnegative");
            valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
            valid(std::isfinite(material.thickness) && material.thickness >= 0.f, where, "thickness must be finite and nonnegative");
        }
        valid(!material.checker_index || *material.checker_index < scene.checkers.size(), where, "checker index is out of range");
        valid(!material.image_index || *material.image_index < scene.images.size(), where, "image index is out of range");
        valid(!(material.checker_index && material.image_index) &&
              !(material.color_texture && (material.checker_index || material.image_index)), where, "multiple color textures");
        std::pair<std::uint32_t, std::uint32_t> color_program{}, roughness_program{};
        if (material.color_texture) {
            valid((!metal || material.conductor_reflectance) && !dielectric, where, "delta material color textures are unsupported");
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
        std::pair<std::uint32_t,std::uint32_t> transmission_program{};
        if (material.transmittance_texture)
            transmission_program = compile_texture(material.transmittance_texture->index,TextureValue::Color,where);
        transmission_roots.push_back({transmission_program.first,transmission_program.second});
        transmission.push_back({material.transmittance.x,material.transmittance.y,material.transmittance.z,material.diffuse_scale});
        remaps.push_back(material.remap_roughness ? 1u : 0u);
        layer_albedo_phase.push_back({material.layer_albedo.x,material.layer_albedo.y,material.layer_albedo.z,material.phase_g});
        const auto substrate = std::max(material.substrate_roughness,.001f);
        substrates.push_back({material.remap_roughness ? substrate*substrate : substrate,material.conductor_reflectance ? 1.f : 0.f});
        const bool plastic = material.kind == MaterialKind::Plastic;
        result.features |= material.kind == MaterialKind::Interface ? static_cast<std::uint32_t>(SceneFeature::Interface) : 0u;
        result.features |= plastic ? static_cast<std::uint32_t>(SceneFeature::Plastic) : 0u;
        result.features |= conductor ? static_cast<std::uint32_t>(SceneFeature::Conductor) : 0u;
        result.features |= dielectric && !thin ? static_cast<std::uint32_t>(SceneFeature::Dielectric) : 0u;
        result.features |= coated ? static_cast<std::uint32_t>(coated_conductor ? SceneFeature::CoatedConductor : SceneFeature::CoatedDiffuse) : 0u;
        result.features |= diffuse_transmission ? static_cast<std::uint32_t>(SceneFeature::DiffuseTransmission) : 0u;
        if (metal) {
            colors.push_back(to_runes(material.conductor_reflectance ? material.color : material.eta));
            absorption_thickness.push_back({material.k.x, material.k.y, material.k.z,coated ? material.thickness : 0.f});
        } else if (dielectric) {
            colors.push_back({});
            absorption_thickness.push_back({});
        } else {
            colors.push_back(to_runes(material.color));
            absorption_thickness.push_back({material.absorption.x, material.absorption.y, material.absorption.z, material.thickness});
        }
        const bool smooth = (metal || dielectric || coated) && material.roughness == 0.f;
        const auto roughness = smooth ? 0.f : std::max(material.roughness, .001f);
        alpha_eta.push_back({material.remap_roughness ? roughness * roughness : roughness,
                             conductor ? 1.f : material.ior});
        kinds.push_back(static_cast<std::uint32_t>(material.kind));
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
        result.images = detail::upload_validated_images(device, scene.images, 1u << 27, metrics);
        result.image_indices = check_gpu(device.create_buffer<std::uint32_t>(images));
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
        if (chosen) program = compile_texture(chosen->index, TextureValue::Float, where);
        alpha_roots.push_back({program.first, program.second});
        result.features |= program.second != 0u ? static_cast<std::uint32_t>(SceneFeature::Cutouts) : 0u;
    }
    const bool has_texture_graph = !program_nodes.empty();
    result.features |= has_texture_graph ? static_cast<std::uint32_t>(SceneFeature::TextureGraph) : 0u;
    if (has_texture_graph) {
        result.texture_nodes = check_gpu(device.create_buffer<runes::uint4>(program_nodes));
        result.texture_values = check_gpu(device.create_buffer<runes::float3>(program_values));
        result.texture_roots = check_gpu(device.create_buffer<runes::uint4>(roots));
    }
    if (has_texture_graph || has_feature(result.features,SceneFeature::Anisotropic))
        result.roughness_remaps = check_gpu(device.create_buffer<std::uint32_t>(remaps));
    if (has_feature(result.features,SceneFeature::Anisotropic)) {
        result.axis_roughness = check_gpu(device.create_buffer<runes::float2>(axis_roughness));
        result.axis_roots = check_gpu(device.create_buffer<runes::uint4>(axis_roots));
    }
    if (result.mix_depth) {
        result.mix_roots = check_gpu(device.create_buffer<runes::uint4>(mix_roots));
        result.mix_amounts = check_gpu(device.create_buffer<float>(mix_amounts));
    }
    if (has_feature(result.features, SceneFeature::Cutouts))
        result.alpha_roots = check_gpu(device.create_buffer<runes::uint2>(alpha_roots));
    if (has_feature(result.features, SceneFeature::SurfaceMapping))
        result.mapping_roots = check_gpu(device.create_buffer<runes::uint4>(mapping_roots));
    if (has_feature(result.features, SceneFeature::DiffuseTransmission)) {
        result.transmission = check_gpu(device.create_buffer<runes::float4>(transmission));
        result.transmission_roots = check_gpu(device.create_buffer<runes::uint2>(transmission_roots));
    }
    if (result.features & gpu::coating_features) {
        result.layer_albedo_phase = check_gpu(device.create_buffer<runes::float4>(layer_albedo_phase));
        result.substrates = check_gpu(device.create_buffer<runes::float2>(substrates));
    }
    return result;
}
} // namespace sowilo

namespace sowilo::gpu {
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
            const auto sample = image_sample(materials.images, a, uv, footprint_u, footprint_v);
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
                if_(channel == 5u, [&] {
                    scalar = (extract<0>(sample)+extract<1>(sample)+extract<2>(sample))/3.f;
                });
                value = make_float3(scalar, scalar, scalar);
            });
        });
        if (has_feature(materials.features, SceneFeature::Checkers))
            if_(op == static_cast<std::uint32_t>(TextureOperation::Checker), [&] {
            value = checker_color(materials, a, uv, footprint_u, footprint_v);
        });
        if_(op == static_cast<std::uint32_t>(TextureOperation::Scale), [&] { value = values.read(a) * values.read(b); });
        if_(op == static_cast<std::uint32_t>(TextureOperation::Sqrt), [&] { value = splat(sqrt(extract<0>(values.read(a)))); });
        values.write(slot, value);
    });
    return values.read(count - 1u);
}
inline UInt resolve_material(const GpuMaterials &materials,U root,const Surface &surface,F random) {
    UInt index = root;
    if (!materials.mix_depth) return index;
    Float draw = random;
    for_(0u,materials.mix_depth,1u,[&](UInt) {
        if_(materials.kinds->read(index) != static_cast<unsigned>(MaterialKind::Mix),[&] { break_(); });
        const auto node = materials.mix_roots->read(index);
        Float amount = materials.mix_amounts->read(index);
        if (has_feature(materials.features,SceneFeature::TextureGraph)) if_(extract<3>(node) != 0u,[&] {
            amount = extract<0>(texture_value(materials,extract<2>(node),extract<3>(node),surface.uv,surface.footprint_u,surface.footprint_v));
        });
        if_else(draw < amount,[&] {
            index = extract<1>(node); draw = draw/amount;
        },[&] {
            index = extract<0>(node); draw = (draw-amount)/(1.f-amount);
        });
        draw = clamp(draw,0.f,0x1.fffffep-1f);
    });
    return index;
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
        if_(image_index != ~0u, [&] { color = image_color(materials.images, image_index, surface.uv,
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
            if_(((kind == 2u) | (kind == 3u) | (kind == 4u) | (kind == 6u)) & (source_roughness == 0.f), [&] { alpha = 0.f; });
        });
    }
    BsdfParameters result{materials.kinds->read(index), color, xyz(absorption), alpha,
        extract<1>(parameters), extract<3>(absorption)};
    if (has_feature(materials.features,SceneFeature::Anisotropic)) {
        const auto axes = materials.axis_roughness->read(index);
        const auto roots = materials.axis_roots->read(index);
        auto axis = [&](F constant,U offset,U count) {
            Float a = alpha, r = constant;
            if (has_feature(materials.features,SceneFeature::TextureGraph)) if_(count > 0u,[&] {
                r = extract<0>(texture_value(materials,offset,count,surface.uv,surface.footprint_u,surface.footprint_v));
            });
            if_(r >= 0.f,[&] {
                a = maximum(r,.001f);
                if_(materials.roughness_remaps->read(index)!=0u,[&] { a=a*a; });
                if_((r==0.f) & (result.kind != 1u),[&] { a=0.f; });
            });
            return a;
        };
        result.alpha = axis(extract<0>(axes),extract<0>(roots),extract<1>(roots));
        result.alpha_v = axis(extract<1>(axes),extract<2>(roots),extract<3>(roots));
        if_((result.alpha > 0.f) | (result.alpha_v > 0.f),[&] {
            result.alpha = maximum(result.alpha,1e-6f); result.alpha_v=maximum(result.alpha_v,1e-6f);
        });
    }
    if (materials.features & coating_features) if_((result.kind == 4u) | (result.kind == 6u),[&] {
        const auto layer = materials.layer_albedo_phase->read(index);
        result.layer_albedo = xyz(layer); result.phase_g = extract<3>(layer);
        if_(result.kind == 6u,[&] {
            const auto substrate = materials.substrates->read(index);
            result.substrate_alpha = extract<0>(substrate);
            if_(extract<1>(substrate) != 0.f,[&] {
                auto k = [](F r) { const auto value = clamp(r,0.f,.9999f); return 2.f*sqrt(value/(1.f-value)); };
                result.absorption = make_float3(k(extract<0>(color)),k(extract<1>(color)),k(extract<2>(color)));
                result.color = splat(Float{1.f});
            });
            result.color = scale(result.color,1.f/result.eta);
            result.absorption = scale(result.absorption,1.f/result.eta);
        });
    });
    if (has_feature(materials.features, SceneFeature::DiffuseTransmission)) if_(result.kind == 5u, [&] {
        const auto transmission = materials.transmission->read(index);
        auto transmittance = xyz(transmission);
        if (has_feature(materials.features, SceneFeature::TextureGraph)) {
            const auto roots = materials.transmission_roots->read(index);
            if_(extract<1>(roots) != 0u,[&] {
                transmittance = texture_value(materials,extract<0>(roots),extract<1>(roots),
                    surface.uv,surface.footprint_u,surface.footprint_v);
            });
        }
        const auto factor = extract<3>(transmission);
        auto scaled = [&](V3 v) {
            return make_float3(minimum(factor*extract<0>(v),1.f),minimum(factor*extract<1>(v),1.f),minimum(factor*extract<2>(v),1.f));
        };
        result.color = scaled(color); result.transmittance = scaled(transmittance);
    });
    return result;
}
} // namespace sowilo::gpu
