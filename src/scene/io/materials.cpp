#include "scene/io/scene_parser.hpp"
#include "surface/validation.hpp"

namespace sowilo::scene_io {
namespace {
MaterialKind parse_material_kind(const Json &surface, const std::string &where) {
    const auto type = word(surface, "type", where);
    if (type == "matte") {
        fields(surface, {"id", "type", "color", "color_texture", "alpha_texture", "normal_texture", "bump_texture"},
               where);
        return MaterialKind::Matte;
    } else if (type == "diffusetransmission") {
        fields(surface,
               {"id", "type", "color", "color_texture", "transmittance", "transmittance_texture", "scale",
                "alpha_texture", "normal_texture", "bump_texture"},
               where);
        return MaterialKind::DiffuseTransmission;
    } else if (type == "coateddiffuse") {
        fields(surface,
               {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "ior", "remap_roughness",
                "thickness", "albedo", "g", "alpha_texture", "normal_texture", "bump_texture"},
               where);
        return MaterialKind::CoatedDiffuse;
    } else if (type == "coatedconductor") {
        fields(surface,
               {"id", "type", "eta", "k", "reflectance", "reflectance_texture", "roughness", "roughness_texture",
                "substrate_roughness", "ior", "remap_roughness", "thickness", "albedo", "g", "alpha_texture",
                "normal_texture", "bump_texture"},
               where);
        return MaterialKind::CoatedConductor;
    } else if (type == "plastic") {
        fields(surface,
               {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                "u_roughness_texture", "v_roughness_texture", "ior", "remap_roughness", "absorption", "thickness",
                "alpha_texture", "normal_texture", "bump_texture"},
               where);
        return MaterialKind::Plastic;
    } else if (type == "conductor") {
        fields(surface,
               {"id", "type", "eta", "k", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                "u_roughness_texture", "v_roughness_texture", "remap_roughness", "alpha_texture", "normal_texture",
                "bump_texture"},
               where);
        return MaterialKind::Conductor;
    } else if (type == "dielectric") {
        fields(surface,
               {"id", "type", "ior", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                "u_roughness_texture", "v_roughness_texture", "remap_roughness", "alpha_texture", "normal_texture",
                "bump_texture"},
               where);
        return MaterialKind::Dielectric;
    } else if (type == "thindielectric") {
        fields(surface, {"id", "type", "ior", "alpha_texture", "normal_texture", "bump_texture"}, where);
        return MaterialKind::ThinDielectric;
    } else if (type == "layered") {
        fields(surface, {"id", "type", "interfaces", "slabs", "alpha_texture", "normal_texture", "bump_texture"},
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
} // namespace
MaterialGraph SceneParser::parse_materials() {
    for (const auto &surface : list(document, "surfaces", root)) {
        const auto where = root + "/surfaces";
        Material material;
        material.kind = parse_material_kind(surface, where);
        material.name = word(surface, "id", where);
        if (material.kind == MaterialKind::DiffuseTransmission) material.color = {.25f, .25f, .25f};
        if (surface.contains("color")) material.color = color(surface.at("color"), where + "/color", true);
        if (material.kind == MaterialKind::DiffuseTransmission) {
            if (surface.contains("transmittance"))
                material.transmittance = color(surface.at("transmittance"), where + "/transmittance", true);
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
        if (surface.contains("absorption"))
            material.absorption = color(surface.at("absorption"), where + "/absorption", false);
        const bool coated =
            material.kind == MaterialKind::CoatedDiffuse || material.kind == MaterialKind::CoatedConductor;
        const bool metal = material.kind == MaterialKind::Conductor || material.kind == MaterialKind::CoatedConductor;
        material.roughness = scalar(surface, "roughness",
                                    metal || material.kind == MaterialKind::Dielectric ? 0.f
                                    : coated                                           ? .1f
                                                                                       : .5f,
                                    where);
        material.ior = scalar(surface, "ior", 1.5f, where);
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
                material.color = color(surface.at("reflectance"), where + "/reflectance", true);
            if (surface.contains("reflectance_texture"))
                material.color_texture = color_texture(surface, "reflectance_texture", where);
        }
        if (metal && !material.conductor_reflectance) {
            material.eta = vec3(required(surface, "eta", where), where + "/eta");
            material.k = vec3(required(surface, "k", where), where + "/k");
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
        scene.materials.push_back(material);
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
