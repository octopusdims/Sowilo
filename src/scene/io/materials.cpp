#include "scene/io/scene_parser.hpp"
#include "surface/validation.hpp"
#include <utility>

namespace sowilo::scene_io {
namespace {
MaterialKind parse_material_kind(const Json &surface, const std::string &where) {
    const auto type = word(surface, "type", where);
    if (type == "matte") {
        fields(surface, {"id", "type", "color", "color_texture", "alpha_texture", "normal_texture", "bump_texture", "bump_space"},
               where);
        return MaterialKind::Matte;
    } else if (type == "principled") {
        fields(surface, {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "ior",
                         "alpha_texture", "normal_texture", "bump_texture", "bump_space", "thin",
                         "metallic", "metallic_texture",
                         "specular_tint", "specular_tint_texture",
                         "anisotropy", "anisotropy_texture",
                         "clearcoat", "clearcoat_texture",
                         "clearcoat_gloss", "clearcoat_gloss_texture",
                         "sheen", "sheen_texture",
                         "sheen_tint", "sheen_tint_texture",
                         "specular_transmission", "specular_transmission_texture",
                         "diffuse_transmission", "diffuse_transmission_texture",
                         "flatness", "flatness_texture"}, where);
        return MaterialKind::Principled;
    } else if (type == "diffusetransmission") {
        fields(surface,
               {"id", "type", "color", "color_texture", "transmittance", "transmittance_texture", "scale",
                "alpha_texture", "normal_texture", "bump_texture", "bump_space"},
               where);
        return MaterialKind::DiffuseTransmission;
    } else if (type == "coateddiffuse") {
        fields(surface,
               {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "ior", "remap_roughness",
                "thickness", "albedo", "g", "alpha_texture", "normal_texture", "bump_texture", "bump_space"},
               where);
        return MaterialKind::CoatedDiffuse;
    } else if (type == "coatedconductor") {
        fields(surface,
               {"id", "type", "eta", "k", "reflectance", "reflectance_texture", "roughness", "roughness_texture",
                "substrate_roughness", "ior", "remap_roughness", "thickness", "albedo", "g", "alpha_texture",
                "normal_texture", "bump_texture", "bump_space"},
               where);
        return MaterialKind::CoatedConductor;
    } else if (type == "plastic") {
        fields(surface,
               {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                "u_roughness_texture", "v_roughness_texture", "ior", "remap_roughness", "absorption", "thickness",
                "alpha_texture", "normal_texture", "bump_texture", "bump_space"},
               where);
        return MaterialKind::Plastic;
    } else if (type == "conductor") {
        fields(surface,
               {"id", "type", "eta", "k", "film_ior", "film_thickness_nm", "roughness", "roughness_texture",
                "u_roughness", "v_roughness", "u_roughness_texture", "v_roughness_texture", "remap_roughness",
                "alpha_texture", "normal_texture", "bump_texture", "bump_space"},
               where);
        return MaterialKind::Conductor;
    } else if (type == "dielectric") {
        fields(surface,
               {"id", "type", "ior", "abbe_number", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                "u_roughness_texture", "v_roughness_texture", "remap_roughness", "alpha_texture", "normal_texture",
                "bump_texture", "bump_space"},
               where);
        return MaterialKind::Dielectric;
    } else if (type == "thindielectric") {
        fields(surface, {"id", "type", "ior", "alpha_texture", "normal_texture", "bump_texture", "bump_space"}, where);
        return MaterialKind::ThinDielectric;
    } else if (type == "dielectricdiffusetransmission") {
        fields(surface,
               {"id", "type", "ior", "roughness", "roughness_texture", "remap_roughness", "transmittance",
                "transmittance_texture", "scale", "alpha_texture", "normal_texture", "bump_texture", "bump_space"},
               where);
        return MaterialKind::DielectricDiffuseTransmission;
    } else if (type == "layered") {
        fields(surface, {"id", "type", "interfaces", "slabs", "alpha_texture", "normal_texture", "bump_texture", "bump_space"},
               where);
        return MaterialKind::Layered;
    } else if (type == "mix") {
        fields(surface, {"id", "type", "first", "second", "amount", "amount_texture", "alpha_texture"}, where);
        return MaterialKind::Mix;
    } else if (type == "interface") {
        fields(surface, {"id", "type"}, where);
        return MaterialKind::Interface;
    } else
        fail(where, "unsupported surface type '" + type + "'");
}

void read_color_parameter(const Json &surface, const char *key, const std::string &where, Vec3 &rgb,
                          std::optional<SpectralCurve> &spectrum, bool reflectance) {
    const auto &value = required(surface, key, where);
    const auto path = where + "/" + key;
    if (value.is_object())
        spectrum = spectral_curve(value, path);
    else
        rgb = reflectance ? color(value, path, true) : vec3(value, path);
}
} // namespace
MaterialGraph SceneParser::parse_materials() {
    for (const auto &surface : list(document, "surfaces", root)) {
        const auto where = root + "/surfaces";
        Material material;
        material.kind = parse_material_kind(surface, where);
        material.name = word(surface, "id", where);
        if (material.kind == MaterialKind::Principled) {
            material.principled.thin = flag(surface, "thin", false, where);
            for (std::size_t i = 0; i < principled_scalar_names.size(); ++i) {
                const auto key = principled_scalar_names[i];
                auto &value = material.principled.*principled_scalar_members[i];
                value = scalar(surface, key, value, where);
                const auto texture_key = std::string(key) + "_texture";
                if (surface.contains(texture_key)) {
                    const auto ref = float_texture(surface, texture_key.c_str(), where, i != 8);
                    const auto &range = texture_bounds[ref.index];
                    if (range.lower[0] < 0.f || range.upper[0] > (i == 8 ? 2.f : 1.f))
                        fail(where + "/" + texture_key, "principled texture is outside its parameter range");
                    material.principled_textures[i] = ref;
                }
            }
        }
        if (material.kind == MaterialKind::DiffuseTransmission) material.color = {.25f, .25f, .25f};
        if (surface.contains("color"))
            read_color_parameter(surface, "color", where, material.color, material.color_spectrum, true);
        const bool glass_diffuse = material.kind == MaterialKind::DielectricDiffuseTransmission;
        if (material.kind == MaterialKind::DiffuseTransmission || glass_diffuse) {
            if (glass_diffuse) material.transmittance = {};
            if (surface.contains("transmittance"))
                read_color_parameter(surface, "transmittance", where, material.transmittance,
                                     material.transmittance_spectrum, true);
            material.diffuse_scale = scalar(surface, "scale", 1.f, where);
            if (surface.contains("transmittance_texture"))
                material.transmittance_texture = color_texture(surface, "transmittance_texture", where);
        }
        if (surface.contains("color_texture")) material.color_texture = color_texture(surface, "color_texture", where);
        if (surface.contains("roughness_texture"))
            material.roughness_texture = float_texture(surface, "roughness_texture", where);
        if (surface.contains("alpha_texture")) material.alpha_texture = float_texture(surface, "alpha_texture", where);
        if (surface.contains("normal_texture"))
            material.normal_texture = color_texture(surface, "normal_texture", where);
        if (surface.contains("bump_texture"))
            material.bump_texture = float_texture(surface, "bump_texture", where, false);
        if (surface.contains("bump_space")) {
            const auto space = word(surface, "bump_space", where);
            if (space != "object" && space != "world") fail(where, "bump_space must be object or world");
            if (!material.bump_texture) fail(where, "bump_space requires bump_texture");
            material.bump_object_space = space == "object";
        }
        if (surface.contains("absorption"))
            material.absorption = color(surface.at("absorption"), where + "/absorption", false);
        const bool coated =
            material.kind == MaterialKind::CoatedDiffuse || material.kind == MaterialKind::CoatedConductor;
        const bool metal = material.kind == MaterialKind::Conductor || material.kind == MaterialKind::CoatedConductor;
        material.roughness = scalar(surface, "roughness",
                                    metal || material.kind == MaterialKind::Dielectric || glass_diffuse ? 0.f
                                    : coated                                           ? .1f
                                                                                       : .5f,
                                    where);
        material.ior = scalar(surface, "ior", 1.5f, where);
        if (surface.contains("abbe_number")) material.abbe_number = scalar(surface, "abbe_number", 0.f, where);
        material.thickness = scalar(surface, "thickness", coated ? .01f : 1.f, where);
        material.remap_roughness = flag(surface, "remap_roughness", true, where);
        if (surface.contains("u_roughness")) material.u_roughness = scalar(surface, "u_roughness", 0.f, where);
        if (surface.contains("v_roughness")) material.v_roughness = scalar(surface, "v_roughness", 0.f, where);
        if (surface.contains("u_roughness_texture"))
            material.u_roughness_texture = float_texture(surface, "u_roughness_texture", where);
        if (surface.contains("v_roughness_texture"))
            material.v_roughness_texture = float_texture(surface, "v_roughness_texture", where);
        material.mix_amount = scalar(surface, "amount", .5f, where);
        if (surface.contains("amount_texture")) material.mix_texture = float_texture(surface, "amount_texture", where);
        if (material.kind == MaterialKind::CoatedConductor) {
            material.substrate_roughness = scalar(surface, "substrate_roughness", 0.f, where);
            material.conductor_reflectance = surface.contains("reflectance") || surface.contains("reflectance_texture");
            if (material.conductor_reflectance && (surface.contains("eta") || surface.contains("k")))
                fail(where, "choose conductor eta/k or reflectance");
            if (surface.contains("reflectance"))
                read_color_parameter(surface, "reflectance", where, material.color, material.color_spectrum, true);
            if (surface.contains("reflectance_texture"))
                material.color_texture = color_texture(surface, "reflectance_texture", where);
        }
        if (material.kind == MaterialKind::Conductor) {
            material.film_ior = scalar(surface, "film_ior", 1.5f, where);
            material.film_thickness_nm = scalar(surface, "film_thickness_nm", 0.f, where);
        }
        if (metal && !material.conductor_reflectance) {
            read_color_parameter(surface, "eta", where, material.eta, material.eta_spectrum, false);
            read_color_parameter(surface, "k", where, material.k, material.k_spectrum, false);
        }
        if (coated) {
            if (surface.contains("albedo"))
                material.layer_albedo = color(surface.at("albedo"), where + "/albedo", true);
            material.phase_g = scalar(surface, "g", 0.f, where);
        }
        if (material.kind == MaterialKind::Layered) {
            const auto &slabs = required(surface, "slabs", where);
            if (!slabs.is_array()) fail(where, "slabs must be an array");
            for (const auto &slab : slabs) {
                fields(slab, {"thickness", "albedo", "g"}, where + "/slabs");
                MaterialSlab value;
                value.thickness = scalar(slab, "thickness", 0.f, where + "/slabs");
                if (slab.contains("albedo")) value.albedo = color(slab.at("albedo"), where + "/slabs/albedo", true);
                value.g = scalar(slab, "g", 0.f, where + "/slabs");
                material.slabs.push_back(value);
            }
        }
        guarded([&] { validate_material(material); }, where);
        insert(material_names, material.name, scene.materials.size(), where);
        scene.materials.push_back(std::move(material));
    }
    for (const auto &surface : list(document, "surfaces", root)) {
        const auto where = root + "/surfaces/" + word(surface, "id", root + "/surfaces");
        auto &m = scene.materials[material_names.at(word(surface, "id", where))];
        if (m.kind == MaterialKind::Layered) {
            const auto &interfaces = required(surface, "interfaces", where);
            if (!interfaces.is_array()) fail(where, "interfaces must be an array");
            for (const auto &name : interfaces) {
                if (!name.is_string()) fail(where, "interface reference must be a string");
                m.interfaces.push_back(reference(material_names, name.get<std::string>(), where + "/interfaces"));
            }
        }
        if (m.kind == MaterialKind::Mix) {
            m.first_material = reference(material_names, word(surface, "first", where), where + "/first");
            m.second_material = reference(material_names, word(surface, "second", where), where + "/second");
        }
    }
    return guarded([&] { return inspect_material_graph(scene.materials); }, root + "/surfaces");
}

} // namespace sowilo::scene_io
