#include "texture/upload_textures.hpp"
#include "surface/prepare_materials.hpp"
#include "surface/material_resources.hpp"
#include "texture/ranges.hpp"
#include "surface/validation.hpp"
#include <limits>
#include <unordered_map>

namespace sowilo {
namespace {
void valid(bool condition, const std::string &where, const char *message) {
    if (!condition) throw std::invalid_argument("materials: " + where + ": " + message);
}

} // namespace

struct MaterialPreparation::Impl {
    const std::vector<Material> &materials;
    TextureInputs textures;
    StartupMetrics *metrics;
    MaterialResources result;
    std::optional<TexturePrograms> programs;
    std::vector<runes::uint4> roots, mapping_roots;
    std::vector<runes::uint2> transmission_roots;
    std::vector<runes::float4> transmission;
    std::vector<runes::float4> layer_albedo_phase;
    std::vector<runes::float2> substrates;
    std::vector<std::uint32_t> remaps;
    std::vector<runes::float3> colors;
    std::vector<runes::float4> absorption_thickness;
    std::vector<runes::float2> alpha_eta;
    std::vector<std::uint32_t> kinds, checkers;
    std::vector<std::uint32_t> images;
    std::vector<runes::float2> axis_roughness;
    std::vector<runes::uint4> axis_roots, mix_roots;
    std::vector<float> mix_amounts;
    std::vector<runes::uint2> alpha_roots;
    std::vector<std::uint32_t> zero_absorption;

    void enable(bool condition, MaterialFeature feature) {
        if (condition) result.features |= static_cast<std::uint32_t>(feature);
    }
    void validate() {
        valid(!materials.empty(), "scene", "materials must not be empty");
        valid(materials.size() <= std::numeric_limits<std::uint32_t>::max() &&
                  textures.checkers.size() <= std::numeric_limits<std::uint32_t>::max() &&
                  textures.images.size() <= std::numeric_limits<std::uint32_t>::max(),
              "scene", "resource count exceeds uint32 indexing");
        result.mix_depth = validate_material_graph(materials);
        enable(result.mix_depth != 0, MaterialFeature::Mix);
        programs.emplace(textures, metrics);
        for (const auto &material : materials) {
            try {
                validate_material(material, textures.images.size(), textures.checkers.size());
                if (material.image_index)
                    validate_reflectance(programs->image_bounds(*material.image_index).upper, "image reflectance");
                if (material.checker_index) {
                    const auto &checker = textures.checkers[*material.checker_index];
                    validate_reflectance(checker.even, "checker colors");
                    validate_reflectance(checker.odd, "checker colors");
                }
            } catch (const std::invalid_argument &error) {
                throw std::invalid_argument("materials: " + std::string(error.what()));
            }
        }
        for (const auto &checker : textures.checkers)
            valid(finite(checker.uv_scale) && finite(checker.uv_offset), "checker '" + checker.name + "'",
                  "UV scale and offset must be finite");
    }
    std::pair<std::uint32_t, std::uint32_t> compile_texture(std::uint32_t root, TextureValue type,
                                                            const std::string &where, bool bounded = true) {
        valid(root < textures.nodes.size(), where, "texture root index is out of range");
        valid(textures.nodes[root].value_type == type, where, "texture root has the wrong value type");
        valid(!bounded || reflectance(programs->bounds(root).upper), where, "texture root must stay in [0,1]");
        return programs->compile(root, type, "materials: " + where);
    }

    void pack() {
        bool zero_plastic = false, full_plastic = false;
        for (const auto &material : materials) {
            const auto zero = zero_absorption_plastic(material);
            zero_absorption.push_back(zero ? 1u : 0u);
            zero_plastic |= zero;
            full_plastic |= material.kind == MaterialKind::Plastic && !zero;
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
            enable(thin, MaterialFeature::ThinDielectric);
            enable(anisotropic, MaterialFeature::Anisotropic);
            enable(coated &&
                       std::max({material.layer_albedo[0], material.layer_albedo[1], material.layer_albedo[2]}) > 0.f,
                   MaterialFeature::LayerScattering);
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
            enable(material.normal_texture || material.bump_texture, MaterialFeature::SurfaceMapping);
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
                {material.transmittance[0], material.transmittance[1], material.transmittance[2], material.diffuse_scale});
            remaps.push_back(material.remap_roughness ? 1u : 0u);
            layer_albedo_phase.push_back(
                {material.layer_albedo[0], material.layer_albedo[1], material.layer_albedo[2], material.phase_g});
            const auto substrate = std::max(material.substrate_roughness, .001f);
            substrates.push_back({material.remap_roughness ? substrate * substrate : substrate,
                                  material.conductor_reflectance ? 1.f : 0.f});
            const bool plastic = material.kind == MaterialKind::Plastic;
            enable(material.kind == MaterialKind::Interface, MaterialFeature::Interface);
            enable(plastic, MaterialFeature::Plastic);
            enable(conductor, MaterialFeature::Conductor);
            enable(dielectric && !thin, MaterialFeature::Dielectric);
            enable(coated, coated_conductor ? MaterialFeature::CoatedConductor : MaterialFeature::CoatedDiffuse);
            enable(diffuse_transmission, MaterialFeature::DiffuseTransmission);
            if (metal) {
                colors.push_back((material.conductor_reflectance ? material.color : material.eta));
                absorption_thickness.push_back(
                    {material.k[0], material.k[1], material.k[2], coated ? material.thickness : 0.f});
            } else if (dielectric) {
                colors.push_back({});
                absorption_thickness.push_back({});
            } else {
                colors.push_back((material.color));
                absorption_thickness.push_back(
                    {material.absorption[0], material.absorption[1], material.absorption[2], material.thickness});
            }
            const bool smooth = (metal || dielectric || coated) && material.roughness == 0.f;
            const auto roughness = smooth ? 0.f : std::max(material.roughness, .001f);
            alpha_eta.push_back(
                {material.remap_roughness ? roughness * roughness : roughness, conductor ? 1.f : material.ior});
            kinds.push_back(material_tag(material.kind));
            checkers.push_back(material.checker_index.value_or(~0u));
            images.push_back(material.image_index.value_or(~0u));
        }
        enable(!textures.checkers.empty(), MaterialFeature::Checkers);
        enable(!textures.images.empty(), MaterialFeature::Images);
        enable(zero_plastic, MaterialFeature::ZeroAbsorptionPlastic);
        enable(zero_plastic && full_plastic, MaterialFeature::MixedPlasticAbsorption);
    }
    MaterialResources upload(const runes::Device &device) {
        result.colors = check_runes(device.create_buffer<runes::float3>(colors));
        result.absorption_thickness = check_runes(device.create_buffer<runes::float4>(absorption_thickness));
        result.alpha_eta = check_runes(device.create_buffer<runes::float2>(alpha_eta));
        result.kinds = check_runes(device.create_buffer<std::uint32_t>(kinds));
        if (has_feature(result.features, MaterialFeature::MixedPlasticAbsorption))
            result.zero_absorption = check_runes(device.create_buffer<std::uint32_t>(zero_absorption));
        result.checker_indices = check_runes(device.create_buffer<std::uint32_t>(checkers));
        result.textures = upload_textures(device, *programs, metrics);
        if (!textures.images.empty()) result.image_indices = check_runes(device.create_buffer<std::uint32_t>(images));
        const bool has_texture_graph = !programs->nodes().empty();
        enable(has_texture_graph, MaterialFeature::TextureGraph);
        if (has_texture_graph) result.texture_roots = check_runes(device.create_buffer<runes::uint4>(roots));
        if (has_texture_graph || has_feature(result.features, MaterialFeature::Anisotropic))
            result.roughness_remaps = check_runes(device.create_buffer<std::uint32_t>(remaps));
        if (has_feature(result.features, MaterialFeature::Anisotropic)) {
            result.axis_roughness = check_runes(device.create_buffer<runes::float2>(axis_roughness));
            result.axis_roots = check_runes(device.create_buffer<runes::uint4>(axis_roots));
        }
        if (result.mix_depth) {
            result.mix_roots = check_runes(device.create_buffer<runes::uint4>(mix_roots));
            result.mix_amounts = check_runes(device.create_buffer<float>(mix_amounts));
        }
        if (has_feature(result.features, MaterialFeature::Cutouts))
            result.alpha_roots = check_runes(device.create_buffer<runes::uint2>(alpha_roots));
        if (has_feature(result.features, MaterialFeature::SurfaceMapping))
            result.mapping_roots = check_runes(device.create_buffer<runes::uint4>(mapping_roots));
        if (has_feature(result.features, MaterialFeature::DiffuseTransmission)) {
            result.transmission = check_runes(device.create_buffer<runes::float4>(transmission));
            result.transmission_roots = check_runes(device.create_buffer<runes::uint2>(transmission_roots));
        }
        if (result.features & sowilo::dsl::coating_features) {
            result.layer_albedo_phase = check_runes(device.create_buffer<runes::float4>(layer_albedo_phase));
            result.substrates = check_runes(device.create_buffer<runes::float2>(substrates));
        }
        return std::move(result);
    }
};
MaterialPreparation::MaterialPreparation(const std::vector<Material> &materials, TextureInputs textures,
                                         StartupMetrics *metrics)
    : impl_{std::make_unique<Impl>(materials, textures, metrics)} {
    impl_->validate();
    impl_->pack();
}
MaterialPreparation::~MaterialPreparation() = default;
void MaterialPreparation::add_alpha_program(std::optional<FloatTextureRef> chosen, const std::string &context) {
    std::pair<std::uint32_t, std::uint32_t> program{};
    if (chosen) program = impl_->compile_texture(chosen->index, TextureValue::Float, context);
    impl_->alpha_roots.push_back({program.first, program.second});
    impl_->enable(program.second != 0u, MaterialFeature::Cutouts);
}
MaterialResources MaterialPreparation::upload(const runes::Device &device) && { return impl_->upload(device); }
} // namespace sowilo
