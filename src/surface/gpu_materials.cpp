#include "surface/gpu_materials.hpp"
#include "texture/ranges.hpp"
#include <limits>
#include <unordered_map>

namespace sowilo {
namespace {
void valid(bool condition, const std::string &where, const char *message) {
    if (!condition) throw std::invalid_argument("GPU materials: " + where + ": " + message);
}
bool reflectance(Vec3 value) {
    return finite(value) && value.x >= 0.f && value.x <= 1.f && value.y >= 0.f && value.y <= 1.f && value.z >= 0.f &&
           value.z <= 1.f;
}

void validate_material(const Material &material, const HostScene &scene) {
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
    const bool anisotropic =
        material.u_roughness || material.v_roughness || material.u_roughness_texture || material.v_roughness_texture;
    valid(!anisotropic || material.kind == MaterialKind::Plastic || material.kind == MaterialKind::Conductor ||
              material.kind == MaterialKind::Dielectric,
          where, "axis roughness requires plastic, conductor or dielectric");
    for (auto value : {material.u_roughness, material.v_roughness})
        valid(!value || (std::isfinite(*value) && *value >= 0 && *value <= 1), where,
              "axis roughness must be in [0,1]");
    const bool coated_conductor = material.kind == MaterialKind::CoatedConductor;
    const bool metal = conductor || coated_conductor;
    const bool coated = material.kind == MaterialKind::CoatedDiffuse || coated_conductor;
    const bool diffuse_transmission = material.kind == MaterialKind::DiffuseTransmission;
    valid(std::isfinite(material.roughness) && material.roughness >= 0.f && material.roughness <= 1.f, where,
          "roughness must be finite and in [0,1]");
    valid(coated_conductor || !material.conductor_reflectance, where,
          "reflectance parameter requires coated conductor");
    if (coated) {
        valid(reflectance(material.layer_albedo), where, "layer albedo must be finite and in [0,1]");
        valid(std::isfinite(material.phase_g) && std::abs(material.phase_g) <= 1.f, where, "phase g must be in [-1,1]");
        valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
        valid(std::isfinite(material.thickness) && material.thickness >= 0.f, where,
              "thickness must be finite and nonnegative");
    }
    if (coated_conductor) {
        valid(std::isfinite(material.substrate_roughness) && material.substrate_roughness > 0.f &&
                  material.substrate_roughness <= 1.f,
              where, "coated conductor requires a rough substrate in (0,1]");
        valid(!material.conductor_reflectance || reflectance(material.color), where,
              "conductor reflectance must stay in [0,1]");
    }
    valid(diffuse_transmission || !material.transmittance_texture, where,
          "transmittance requires diffuse transmission");
    if (diffuse_transmission) {
        valid(reflectance(material.transmittance), where, "transmittance must be finite and in [0,1]");
        valid(std::isfinite(material.diffuse_scale) && material.diffuse_scale >= 0.f, where,
              "diffuse scale must be finite and nonnegative");
    }
    if (metal) {
        valid(finite(material.eta) && material.eta.x > 0.f && material.eta.y > 0.f && material.eta.z > 0.f, where,
              "conductor eta must be finite and positive");
        valid(finite(material.k) && material.k.x >= 0.f && material.k.y >= 0.f && material.k.z >= 0.f, where,
              "conductor k must be finite and nonnegative");
        valid(material.conductor_reflectance || (!material.checker_index && !material.image_index), where,
              "conductor color textures are unsupported");
    } else if (dielectric) {
        valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
        valid(!material.checker_index && !material.image_index, where, "dielectric color textures are unsupported");
    } else {
        valid(reflectance(material.color), where, "color must be finite reflectance in [0,1]");
        valid(finite(material.absorption) && material.absorption.x >= 0.f && material.absorption.y >= 0.f &&
                  material.absorption.z >= 0.f,
              where, "absorption must be finite and nonnegative");
        valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
        valid(std::isfinite(material.thickness) && material.thickness >= 0.f, where,
              "thickness must be finite and nonnegative");
    }
    valid(!material.checker_index || *material.checker_index < scene.checkers.size(), where,
          "checker index is out of range");
    valid(!material.image_index || *material.image_index < scene.images.size(), where, "image index is out of range");
    valid(!(material.checker_index && material.image_index) &&
              !(material.color_texture && (material.checker_index || material.image_index)),
          where, "multiple color textures");
    if (material.color_texture)
        valid((!metal || material.conductor_reflectance) && !dielectric, where,
              "delta material color textures are unsupported");
    valid(!(material.normal_texture && material.bump_texture), where, "choose either normal_texture or bump_texture");
}

struct MaterialPreparation {
    const HostScene &scene;
    StartupMetrics *metrics;
    GpuMaterials result;
    std::vector<std::uint32_t> topology;
    std::vector<TextureRange> bounds;
    std::vector<runes::uint4> program_nodes, roots, mapping_roots;
    std::vector<runes::uint2> transmission_roots;
    std::vector<runes::float4> transmission;
    std::vector<runes::float4> layer_albedo_phase;
    std::vector<runes::float2> substrates;
    std::vector<runes::float3> program_values;
    std::vector<std::uint32_t> remaps;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> programs;
    std::vector<runes::float3> colors, even, odd;
    std::vector<runes::float4> absorption_thickness, transforms;
    std::vector<runes::float2> alpha_eta;
    std::vector<std::uint32_t> kinds, checkers;
    std::vector<std::uint32_t> images;
    std::vector<runes::float2> axis_roughness;
    std::vector<runes::uint4> axis_roots, mix_roots;
    std::vector<float> mix_amounts;
    std::vector<runes::uint2> alpha_roots;

    void enable(bool condition, SceneFeature feature) {
        if (condition) result.features |= static_cast<std::uint32_t>(feature);
    }
    void validate() {
        valid(!scene.materials.empty(), "scene", "materials must not be empty");
        valid(scene.materials.size() <= std::numeric_limits<std::uint32_t>::max() &&
                  scene.checkers.size() <= std::numeric_limits<std::uint32_t>::max() &&
                  scene.images.size() <= std::numeric_limits<std::uint32_t>::max(),
              "scene", "resource count exceeds uint32 indexing");
        result.mix_depth = validate_material_graph(scene.materials);
        enable(result.mix_depth != 0, SceneFeature::Mix);
        auto image_resource = [&](std::uint32_t i) { return image_pixel_owner(scene.images, i); };
        for (std::uint32_t i = 0; i < scene.images.size(); ++i) (void)image_resource(i);
        const auto statistics = prepare_image_statistics(scene.images, metrics);
        StartupTimer graph{metrics, "texture_graph_prepare"};
        topology = texture_topology(scene.textures, scene.images.size(), scene.checkers.size());
        bounds = texture_ranges(scene.textures, topology, scene.images, scene.checkers, statistics);
        graph.finish();
        for (const auto &material : scene.materials) validate_material(material, scene);
        for (const auto &checker : scene.checkers) {
            const auto where = "checker '" + checker.name + "'";
            valid(reflectance(checker.even) && reflectance(checker.odd), where,
                  "colors must be finite reflectances in [0,1]");
            valid(std::isfinite(checker.uv_scale.x) && std::isfinite(checker.uv_scale.y) &&
                      std::isfinite(checker.uv_offset.x) && std::isfinite(checker.uv_offset.y),
                  where, "UV scale and offset must be finite");
        }
    }
    std::pair<std::uint32_t, std::uint32_t> compile_texture(std::uint32_t root, TextureValue type,
                                                            const std::string &where, bool bounded = true) {
        valid(root < scene.textures.size(), where, "texture root index is out of range");
        valid(scene.textures[root].value_type == type, where, "texture root has the wrong value type");
        valid(!bounded || reflectance(bounds[root].upper), where, "texture root must stay in [0,1]");
        if (programs.contains(root)) return programs.at(root);
        const auto program = texture_program(scene.textures, topology, root);
        valid(program_nodes.size() <= std::numeric_limits<std::uint32_t>::max() - program.size(), where,
              "too many texture instructions");
        const auto range =
            std::pair{static_cast<std::uint32_t>(program_nodes.size()), static_cast<std::uint32_t>(program.size())};
        std::unordered_map<std::uint32_t, std::uint32_t> slots;
        for (const auto i : program) {
            const auto &node = scene.textures[i];
            auto a = node.first, b = node.second;
            if (node.operation == TextureOperation::Scale) {
                a = slots.at(a);
                b = slots.at(b);
            } else if (node.operation == TextureOperation::Sqrt)
                a = slots.at(a);
            slots.emplace(i, static_cast<std::uint32_t>(slots.size()));
            program_nodes.push_back({static_cast<std::uint32_t>(node.operation), a, b,
                                     texture_meta(node.channel, node.value_type == TextureValue::Float)});
            program_values.push_back(to_runes(node.value));
        }
        programs.emplace(root, range);
        return range;
    }

    void pack() {
        for (const auto &material : scene.materials) {
            const auto where = "material '" + material.name + "'";
            const bool conductor = material.kind == MaterialKind::Conductor;
            const bool thin = material.kind == MaterialKind::ThinDielectric;
            const bool dielectric = material.kind == MaterialKind::Dielectric || thin;
            const bool coated_conductor = material.kind == MaterialKind::CoatedConductor;
            const bool metal = conductor || coated_conductor;
            const bool coated = material.kind == MaterialKind::CoatedDiffuse || coated_conductor;
            const bool diffuse_transmission = material.kind == MaterialKind::DiffuseTransmission;
            const bool anisotropic = material.u_roughness || material.v_roughness || material.u_roughness_texture ||
                                     material.v_roughness_texture;
            enable(thin, SceneFeature::ThinDielectric);
            enable(anisotropic, SceneFeature::Anisotropic);
            enable(coated &&
                       std::max({material.layer_albedo.x, material.layer_albedo.y, material.layer_albedo.z}) > 0.f,
                   SceneFeature::LayerScattering);
            axis_roughness.push_back({material.u_roughness.value_or(-1.f), material.v_roughness.value_or(-1.f)});
            std::pair<std::uint32_t, std::uint32_t> up{}, vp{}, mp{};
            if (material.u_roughness_texture)
                up = compile_texture(material.u_roughness_texture->index, TextureValue::Float, where);
            if (material.v_roughness_texture)
                vp = compile_texture(material.v_roughness_texture->index, TextureValue::Float, where);
            if (material.mix_texture) mp = compile_texture(material.mix_texture->index, TextureValue::Float, where);
            axis_roots.push_back({up.first, up.second, vp.first, vp.second});
            mix_roots.push_back({material.first_material, material.second_material, mp.first, mp.second});
            mix_amounts.push_back(material.mix_amount);
            std::pair<std::uint32_t, std::uint32_t> color_program{}, roughness_program{};
            if (material.color_texture) {
                color_program = compile_texture(material.color_texture->index, TextureValue::Color, where);
            }
            if (material.roughness_texture) {
                roughness_program = compile_texture(material.roughness_texture->index, TextureValue::Float, where);
            }
            if (material.alpha_texture)
                (void)compile_texture(material.alpha_texture->index, TextureValue::Float, where);
            std::pair<std::uint32_t, std::uint32_t> normal_program{}, bump_program{};
            if (material.normal_texture)
                normal_program = compile_texture(material.normal_texture->index, TextureValue::Color, where);
            if (material.bump_texture)
                bump_program = compile_texture(material.bump_texture->index, TextureValue::Float, where, false);
            mapping_roots.push_back(
                {normal_program.first, normal_program.second, bump_program.first, bump_program.second});
            enable(material.normal_texture || material.bump_texture, SceneFeature::SurfaceMapping);
            result.normal_maps |= material.normal_texture.has_value();
            result.bump_maps |= material.bump_texture.has_value();
            result.roughness_maps |= material.roughness_texture.has_value();
            result.axis_maps |= material.u_roughness_texture.has_value() || material.v_roughness_texture.has_value();
            result.color_maps |= material.color_texture.has_value();
            result.color_images |= material.image_index.has_value();
            result.color_checkers |= material.checker_index.has_value();
            roots.push_back(
                {color_program.first, color_program.second, roughness_program.first, roughness_program.second});
            std::pair<std::uint32_t, std::uint32_t> transmission_program{};
            if (material.transmittance_texture)
                transmission_program =
                    compile_texture(material.transmittance_texture->index, TextureValue::Color, where);
            transmission_roots.push_back({transmission_program.first, transmission_program.second});
            transmission.push_back(
                {material.transmittance.x, material.transmittance.y, material.transmittance.z, material.diffuse_scale});
            remaps.push_back(material.remap_roughness ? 1u : 0u);
            layer_albedo_phase.push_back(
                {material.layer_albedo.x, material.layer_albedo.y, material.layer_albedo.z, material.phase_g});
            const auto substrate = std::max(material.substrate_roughness, .001f);
            substrates.push_back({material.remap_roughness ? substrate * substrate : substrate,
                                  material.conductor_reflectance ? 1.f : 0.f});
            const bool plastic = material.kind == MaterialKind::Plastic;
            enable(material.kind == MaterialKind::Interface, SceneFeature::Interface);
            enable(plastic, SceneFeature::Plastic);
            enable(conductor, SceneFeature::Conductor);
            enable(dielectric && !thin, SceneFeature::Dielectric);
            enable(coated, coated_conductor ? SceneFeature::CoatedConductor : SceneFeature::CoatedDiffuse);
            enable(diffuse_transmission, SceneFeature::DiffuseTransmission);
            if (metal) {
                colors.push_back(to_runes(material.conductor_reflectance ? material.color : material.eta));
                absorption_thickness.push_back(
                    {material.k.x, material.k.y, material.k.z, coated ? material.thickness : 0.f});
            } else if (dielectric) {
                colors.push_back({});
                absorption_thickness.push_back({});
            } else {
                colors.push_back(to_runes(material.color));
                absorption_thickness.push_back(
                    {material.absorption.x, material.absorption.y, material.absorption.z, material.thickness});
            }
            const bool smooth = (metal || dielectric || coated) && material.roughness == 0.f;
            const auto roughness = smooth ? 0.f : std::max(material.roughness, .001f);
            alpha_eta.push_back(
                {material.remap_roughness ? roughness * roughness : roughness, conductor ? 1.f : material.ior});
            kinds.push_back(material_tag(material.kind));
            checkers.push_back(material.checker_index.value_or(~0u));
            images.push_back(material.image_index.value_or(~0u));
        }
        enable(!scene.checkers.empty(), SceneFeature::Checkers);
        for (const auto &checker : scene.checkers) {
            even.push_back(to_runes(checker.even));
            odd.push_back(to_runes(checker.odd));
            transforms.push_back({checker.uv_scale.x, checker.uv_scale.y, checker.uv_offset.x, checker.uv_offset.y});
        }
        if (even.empty()) {
            even.push_back({});
            odd.push_back({});
            transforms.push_back({1, 1, 0, 0});
        }
        // Per-instance cutout programs compile into the same instruction stream as
        // material color/roughness graphs, so they must be built before the shared
        // graph buffers are sized and uploaded below.
        for (const auto &instance : scene.instances) {
            const auto where = "instance '" + instance.name + "'";
            valid(instance.material_index < scene.materials.size(), where, "material index is out of range");
            const auto &fallback = scene.materials[instance.material_index].alpha_texture;
            const auto chosen = instance.alpha_texture ? instance.alpha_texture : fallback;
            std::pair<std::uint32_t, std::uint32_t> program{};
            if (chosen) program = compile_texture(chosen->index, TextureValue::Float, where);
            alpha_roots.push_back({program.first, program.second});
            enable(program.second != 0u, SceneFeature::Cutouts);
        }
        enable(!scene.images.empty(), SceneFeature::Images);
        enable(!program_nodes.empty(), SceneFeature::TextureGraph);
    }
    GpuMaterials upload(const runes::Device &device) {
        result.colors = check_gpu(device.create_buffer<runes::float3>(colors));
        result.absorption_thickness = check_gpu(device.create_buffer<runes::float4>(absorption_thickness));
        result.alpha_eta = check_gpu(device.create_buffer<runes::float2>(alpha_eta));
        result.kinds = check_gpu(device.create_buffer<std::uint32_t>(kinds));
        result.checker_indices = check_gpu(device.create_buffer<std::uint32_t>(checkers));
        result.checker_even = check_gpu(device.create_buffer<runes::float3>(even));
        result.checker_odd = check_gpu(device.create_buffer<runes::float3>(odd));
        result.checker_transforms = check_gpu(device.create_buffer<runes::float4>(transforms));
        if (!scene.images.empty()) {
            result.images = detail::upload_validated_images(device, scene.images, 1u << 27, metrics);
            result.image_indices = check_gpu(device.create_buffer<std::uint32_t>(images));
        }
        const bool has_texture_graph = !program_nodes.empty();
        if (has_texture_graph) {
            result.texture_nodes = check_gpu(device.create_buffer<runes::uint4>(program_nodes));
            result.texture_values = check_gpu(device.create_buffer<runes::float3>(program_values));
            result.texture_roots = check_gpu(device.create_buffer<runes::uint4>(roots));
        }
        if (has_texture_graph || has_feature(result.features, SceneFeature::Anisotropic))
            result.roughness_remaps = check_gpu(device.create_buffer<std::uint32_t>(remaps));
        if (has_feature(result.features, SceneFeature::Anisotropic)) {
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
        return std::move(result);
    }
};
} // namespace

GpuMaterials upload_materials(const runes::Device &device, const HostScene &scene, StartupMetrics *metrics) {
    StartupTimer total{metrics, "materials_prepare"};
    if (scene.materials.empty() && scene.instances.empty() && !scene.volumes.empty()) return {};
    MaterialPreparation preparation{scene, metrics};
    preparation.validate();
    preparation.pack();
    return preparation.upload(device);
}
} // namespace sowilo
