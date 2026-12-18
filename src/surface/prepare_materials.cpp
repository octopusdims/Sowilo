#include "core/math.hpp"
#include "texture/upload_textures.hpp"
#include "surface/prepare_materials.hpp"
#include "surface/material_resources.hpp"
#include "texture/ranges.hpp"
#include "surface/validation.hpp"
#include <algorithm>
#include <limits>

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
    bool spectral;
    MaterialResources result;
    std::optional<TexturePrograms> programs;
    std::vector<MaterialCoefficients> coefficients;
    std::vector<MaterialTextures> bindings;
    std::vector<MaterialMapping> mappings;
    std::vector<MaterialTransmission> transmission;
    std::vector<MaterialAxes> axes;
    std::vector<MaterialMix> mixes;
    std::vector<MaterialSpectra> spectra;
    std::vector<MaterialPrincipled> principled;
    std::vector<runes::float2> spectral_knots;
    std::vector<TextureProgram> alpha_programs;
    MaterialGraph graph;
    std::vector<LayerNode> stack_nodes;
    std::vector<std::uint32_t> stack_interfaces;
    std::vector<LayerMedium> stack_media;

    void enable(bool condition, MaterialFeature feature) {
        if (condition) result.features |= static_cast<std::uint32_t>(feature);
    }
    void validate() {
        valid(!materials.empty(), "scene", "materials must not be empty");
        valid(materials.size() <= std::numeric_limits<std::uint32_t>::max() &&
                  textures.checkers.size() <= std::numeric_limits<std::uint32_t>::max() &&
                  textures.images.size() <= std::numeric_limits<std::uint32_t>::max(),
              "scene", "resource count exceeds uint32 indexing");
        graph = inspect_material_graph(materials);
        result.mix_depth = graph.mix_depth;
        result.layer_stack_depth = graph.depth;
        programs.emplace(textures, metrics);
        for (const auto &material : materials) {
            try {
                validate_material(material);
                if (spectral && material.kind == MaterialKind::Principled)
                    throw std::invalid_argument("principled currently requires RGB transport");
                if (!spectral && material.has_spectral_input())
                    throw std::invalid_argument("material '" + material.name +
                                                "': spectral input requires spectral mode");
            } catch (const std::invalid_argument &error) {
                throw std::invalid_argument("materials: " + std::string(error.what()));
            }
        }
        for (const auto &checker : textures.checkers)
            valid(finite(checker.uv_scale) && finite(checker.uv_offset), "checker '" + checker.name + "'",
                  "UV scale and offset must be finite");
    }
    const TextureNode &validate_texture(std::uint32_t root, TextureValue type, const std::string &where,
                                        bool bounded = true) {
        valid(root < textures.nodes.size(), where, "texture root index is out of range");
        valid(textures.nodes[root].value_type == type, where, "texture root has the wrong value type");
        const auto &range = programs->bounds(root);
        valid(!bounded || (reflectance(range.lower) && reflectance(range.upper)), where,
              "texture root must stay in [0,1]");
        return textures.nodes[root];
    }
    TextureProgram compile_texture(std::uint32_t root, TextureValue type, const std::string &where,
                                   bool bounded = true) {
        (void)validate_texture(root, type, where, bounded);
        return programs->compile(root, type, "materials: " + where);
    }

    void prepare() {
        std::vector<std::uint32_t> algorithms;
        auto register_algorithm = [&](MaterialKind kind) {
            const auto tag = material_tag(kind);
            if (std::find(algorithms.begin(), algorithms.end(), tag) == algorithms.end()) algorithms.push_back(tag);
        };
        for (const auto &material : materials) {
            const auto where = "material '" + material.name + "'";
            const bool conductor = material.kind == MaterialKind::Conductor;
            const bool is_principled = material.kind == MaterialKind::Principled;
            enable(is_principled, MaterialFeature::Principled);
            const bool thin = material.kind == MaterialKind::ThinDielectric;
            const bool glass_diffuse = material.kind == MaterialKind::DielectricDiffuseTransmission;
            const bool dielectric = material.kind == MaterialKind::Dielectric || thin || glass_diffuse;
            const bool coated_conductor = material.kind == MaterialKind::CoatedConductor;
            const bool metal = conductor || coated_conductor;
            const bool coated = material.kind == MaterialKind::CoatedDiffuse || coated_conductor;
            const bool diffuse_transmission = material.kind == MaterialKind::DiffuseTransmission || glass_diffuse;
            const bool anisotropic = material.u_roughness || material.v_roughness || material.u_roughness_texture ||
                                     material.v_roughness_texture ||
                                     (is_principled && (material.principled.anisotropy > 0.f || material.principled_textures[2]));
            enable(anisotropic, MaterialFeature::Anisotropic);
            enable(coated, MaterialFeature::Coating);
            enable(coated || material.kind == MaterialKind::Layered, MaterialFeature::Layered);
            TextureProgram up{}, vp{}, mp{};
            if (material.u_roughness_texture)
                up = compile_texture(material.u_roughness_texture->index, TextureValue::Float, where);
            if (material.v_roughness_texture)
                vp = compile_texture(material.v_roughness_texture->index, TextureValue::Float, where);
            if (material.mix_texture) mp = compile_texture(material.mix_texture->index, TextureValue::Float, where);
            axes.push_back({{material.u_roughness.value_or(-1.f), material.v_roughness.value_or(-1.f)}, up, vp});
            mixes.push_back({material.first_material, material.second_material, material.mix_amount, mp});
            MaterialPrincipled pp{material.principled};
            for (std::size_t i = 0; i < material.principled_textures.size(); ++i) {
                if (!material.principled_textures[i]) continue;
                const auto root = material.principled_textures[i]->index;
                const auto limit = i == 8 ? 2.f : 1.f;
                pp.*principled_program_members[i] = compile_texture(root, TextureValue::Float, where, false);
                const auto &range = programs->bounds(root);
                valid(range.lower[0] >= 0.f && range.upper[0] <= limit, where,
                      "principled texture is outside its parameter range");
            }
            principled.push_back(pp);
            TextureProgram color_program{}, roughness_program{};
            std::uint32_t checker = ~0u, image = ~0u;
            if (material.color_texture) {
                const auto &node = validate_texture(material.color_texture->index, TextureValue::Color, where);
                if (node.operation == TextureOperation::Image)
                    image = node.first;
                else if (node.operation == TextureOperation::Checker)
                    checker = node.first;
                else
                    color_program = programs->compile(material.color_texture->index, TextureValue::Color, where);
            }
            if (material.roughness_texture) {
                roughness_program = compile_texture(material.roughness_texture->index, TextureValue::Float, where);
            }
            if (material.alpha_texture)
                (void)compile_texture(material.alpha_texture->index, TextureValue::Float, where);
            TextureProgram normal_program{}, bump_program{};
            if (material.normal_texture)
                normal_program = compile_texture(material.normal_texture->index, TextureValue::Color, where);
            if (material.bump_texture)
                bump_program = compile_texture(material.bump_texture->index, TextureValue::Float, where, false);
            mappings.push_back({normal_program, bump_program, material.bump_object_space});
            enable(material.normal_texture || material.bump_texture, MaterialFeature::SurfaceMapping);
            bindings.push_back({color_program, roughness_program, checker, image, material.remap_roughness});
            TextureProgram transmission_program{};
            if (material.transmittance_texture)
                transmission_program =
                    compile_texture(material.transmittance_texture->index, TextureValue::Color, where);
            transmission.push_back({material.transmittance, material.diffuse_scale, transmission_program});
            enable(diffuse_transmission, MaterialFeature::DiffuseTransmission);
            MaterialCoefficients prepared;
            prepared.kind = material_tag(material.kind);
            if (metal) {
                prepared.color = material.conductor_reflectance ? material.color : material.eta;
                prepared.absorption = material.k;
                prepared.thickness = coated ? material.thickness : 0.f;
            } else if (!dielectric) {
                prepared.color = material.color;
                prepared.absorption = material.absorption;
                prepared.thickness = material.thickness;
            }
            const bool smooth = (metal || dielectric || coated || is_principled) && material.roughness == 0.f;
            const auto roughness = smooth ? 0.f : std::max(material.roughness, .001f);
            prepared.alpha = material.remap_roughness ? roughness * roughness : roughness;
            prepared.eta = conductor ? 1.f : material.ior;
            if (conductor) prepared.film = {material.film_ior, material.film_thickness_nm};
            coefficients.push_back(prepared);
            if (spectral) {
                auto curve = [&](const std::optional<SpectralCurve> &input) {
                    if (!input) return runes::uint2{};
                    const auto ref = append_spectral_curve(spectral_knots, *input);
                    return runes::uint2{ref.offset, ref.count};
                };
                const float dispersion = material.abbe_number
                                             ? float(dielectric_dispersion_scale(material.ior, *material.abbe_number))
                                             : 0.f;
                spectra.push_back({curve(material.color_spectrum), curve(material.transmittance_spectrum),
                                   curve(material.eta_spectrum), curve(material.k_spectrum), dispersion,
                                   material.conductor_reflectance});
            }
            if (coated) {
                register_algorithm(MaterialKind::Dielectric);
                register_algorithm(coated_conductor ? MaterialKind::Conductor : MaterialKind::Matte);
            } else if (!is_layered_or_mix(material.kind) && material.kind != MaterialKind::Interface) {
                register_algorithm(material.kind);
            }
        }
        result.bsdf_candidates = runes::DispatchCandidates{algorithms};
        if (has_feature(result.features, MaterialFeature::Layered)) prepare_stacks();
    }
    void prepare_stacks() {
        stack_nodes.resize(materials.size());
        auto index = [](std::size_t value) {
            if (value >= std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("layered resource count exceeds uint32 indexing");
            return static_cast<std::uint32_t>(value);
        };
        auto append_medium = [&](float thickness, Vec3 albedo, float g) {
            stack_media.push_back({thickness, albedo, std::clamp(g, -.99f, .99f)});
        };
        auto append_leaf = [&](LayerNode leaf) {
            stack_interfaces.push_back(index(stack_nodes.size()));
            stack_nodes.push_back(leaf);
        };
        for (std::uint32_t i = 0; i < materials.size(); ++i) {
            const auto &m = materials[i];
            LayerNode node;
            node.source = i;
            node.flags = (graph.delta[i] ? layer_has_delta : 0u) | (graph.continuous[i] ? layer_has_continuous : 0u);
            if (m.kind == MaterialKind::Mix) {
                node.kind = unsigned(LayerNodeKind::Mix);
            } else if (m.kind == MaterialKind::Layered || m.kind == MaterialKind::CoatedDiffuse ||
                       m.kind == MaterialKind::CoatedConductor) {
                node.kind = unsigned(LayerNodeKind::Stack);
                node.offset = index(stack_interfaces.size());
                node.slab_offset = index(stack_media.size());
                if (m.kind == MaterialKind::Layered) {
                    node.count = index(m.interfaces.size());
                    stack_interfaces.insert(stack_interfaces.end(), m.interfaces.begin(), m.interfaces.end());
                    for (const auto &slab : m.slabs) append_medium(slab.thickness, slab.albedo, slab.g);
                } else {
                    node.count = 2;
                    node.flags |= layer_mirrored;
                    const auto substrate = std::max(m.substrate_roughness, .001f);
                    append_leaf({.source = i, .role = unsigned(LayerLeafRole::CoatTop)});
                    append_leaf({.source = i,
                                 .role = unsigned(LayerLeafRole::CoatBottom),
                                 .flags = m.conductor_reflectance ? layer_substrate_reflectance : 0u,
                                 .substrate_alpha = m.remap_roughness ? substrate * substrate : substrate});
                    append_medium(m.thickness, m.layer_albedo, m.phase_g);
                }
            }
            stack_nodes[i] = node;
        }
        (void)index(stack_nodes.size());
        (void)index(stack_interfaces.size());
        (void)index(stack_media.size());
    }
    MaterialResources upload(const runes::Device &device) {
        result.coefficients = check_runes(device.create_immutable_buffer<MaterialCoefficients>(coefficients));
        result.bindings = check_runes(device.create_immutable_buffer<MaterialTextures>(bindings));
        result.textures = upload_textures(device, *programs, metrics);
        const bool has_texture_graph = !programs->instructions().empty();
        enable(has_texture_graph, MaterialFeature::TextureGraph);
        if (has_feature(result.features, MaterialFeature::Anisotropic))
            result.axes = check_runes(device.create_immutable_buffer<MaterialAxes>(axes));
        if (has_feature(result.features, MaterialFeature::Principled))
            result.principled = check_runes(device.create_immutable_buffer<MaterialPrincipled>(principled));
        if (result.mix_depth) result.mixes = check_runes(device.create_immutable_buffer<MaterialMix>(mixes));
        if (spectral) {
            result.spectra = check_runes(device.create_immutable_buffer<MaterialSpectra>(spectra));
            if (!spectral_knots.empty()) result.spectral_knots = upload_spectral_curves(device, spectral_knots);
        }
        if (has_feature(result.features, MaterialFeature::Cutouts))
            result.alpha_programs = check_runes(device.create_immutable_buffer<TextureProgram>(alpha_programs));
        if (has_feature(result.features, MaterialFeature::SurfaceMapping))
            result.mappings = check_runes(device.create_immutable_buffer<MaterialMapping>(mappings));
        if (has_feature(result.features, MaterialFeature::DiffuseTransmission))
            result.transmission = check_runes(device.create_immutable_buffer<MaterialTransmission>(transmission));
        if (!stack_nodes.empty()) {
            result.stack_nodes = check_runes(device.create_immutable_buffer<LayerNode>(stack_nodes));
            // Empty slab tables still need a valid binding in recorded branches.
            if (stack_media.empty()) stack_media.push_back({});
            result.stack_interfaces = check_runes(device.create_immutable_buffer<std::uint32_t>(stack_interfaces));
            result.stack_media = check_runes(device.create_immutable_buffer<LayerMedium>(stack_media));
        }
        return std::move(result);
    }
};
MaterialPreparation::MaterialPreparation(const std::vector<Material> &materials, TextureInputs textures,
                                         StartupMetrics *metrics, bool spectral)
    : impl_{std::make_unique<Impl>(materials, textures, metrics, spectral)} {
    impl_->validate();
    impl_->prepare();
}
MaterialPreparation::~MaterialPreparation() = default;
void MaterialPreparation::add_alpha_program(std::optional<FloatTextureRef> chosen, const std::string &context) {
    TextureProgram program{};
    if (chosen) program = impl_->compile_texture(chosen->index, TextureValue::Float, context);
    impl_->alpha_programs.push_back(program);
    impl_->enable(program.count != 0u, MaterialFeature::Cutouts);
}
MaterialResources MaterialPreparation::upload(const runes::Device &device) && { return impl_->upload(device); }
} // namespace sowilo
