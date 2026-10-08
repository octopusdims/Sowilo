#include "scene/io/scene_parser.hpp"

namespace sowilo::scene_io {
void SceneParser::parse_materials() {
    for (const auto &surface : list(document, "surfaces", root)) {
        const auto where = root + "/surfaces";
        const auto type = word(surface, "type", where);
        if (type == "matte")
            fields(surface, {"id", "type", "color", "color_texture", "alpha_texture", "normal_texture", "bump_texture"},
                   where);
        else if (type == "diffusetransmission")
            fields(surface,
                   {"id", "type", "color", "color_texture", "transmittance", "transmittance_texture", "scale",
                    "alpha_texture", "normal_texture", "bump_texture"},
                   where);
        else if (type == "coateddiffuse")
            fields(surface,
                   {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "ior", "remap_roughness",
                    "thickness", "albedo", "g", "alpha_texture", "normal_texture", "bump_texture"},
                   where);
        else if (type == "coatedconductor")
            fields(surface,
                   {"id", "type", "eta", "k", "reflectance", "reflectance_texture", "roughness", "roughness_texture",
                    "substrate_roughness", "ior", "remap_roughness", "thickness", "albedo", "g", "alpha_texture",
                    "normal_texture", "bump_texture"},
                   where);
        else if (type == "plastic")
            fields(surface,
                   {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "u_roughness",
                    "v_roughness", "u_roughness_texture", "v_roughness_texture", "ior", "remap_roughness", "absorption",
                    "thickness", "alpha_texture", "normal_texture", "bump_texture"},
                   where);
        else if (type == "conductor")
            fields(surface,
                   {"id", "type", "eta", "k", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                    "u_roughness_texture", "v_roughness_texture", "remap_roughness", "alpha_texture", "normal_texture",
                    "bump_texture"},
                   where);
        else if (type == "dielectric")
            fields(surface,
                   {"id", "type", "ior", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                    "u_roughness_texture", "v_roughness_texture", "remap_roughness", "alpha_texture", "normal_texture",
                    "bump_texture"},
                   where);
        else if (type == "thindielectric")
            fields(surface, {"id", "type", "ior", "alpha_texture", "normal_texture", "bump_texture"}, where);
        else if (type == "mix")
            fields(surface, {"id", "type", "first", "second", "amount", "amount_texture", "alpha_texture"}, where);
        else if (type == "interface")
            fields(surface, {"id", "type"}, where);
        else
            fail(where, "unsupported surface type '" + type + "'");
        Material material;
        material.name = word(surface, "id", where);
        if (type == "matte")
            material.kind = MaterialKind::Matte;
        else if (type == "diffusetransmission") {
            material.kind = MaterialKind::DiffuseTransmission;
            material.color = {.25f, .25f, .25f};
        } else if (type == "plastic")
            material.kind = MaterialKind::Plastic;
        else if (type == "coateddiffuse")
            material.kind = MaterialKind::CoatedDiffuse;
        else if (type == "coatedconductor")
            material.kind = MaterialKind::CoatedConductor;
        else if (type == "conductor")
            material.kind = MaterialKind::Conductor;
        else if (type == "thindielectric")
            material.kind = MaterialKind::ThinDielectric;
        else if (type == "mix")
            material.kind = MaterialKind::Mix;
        else if (type == "interface")
            material.kind = MaterialKind::Interface;
        else
            material.kind = MaterialKind::Dielectric;
        if (surface.contains("color")) material.color = color(surface.at("color"), where + "/color", true);
        if (type == "diffusetransmission") {
            if (surface.contains("transmittance"))
                material.transmittance = color(surface.at("transmittance"), where + "/transmittance", true);
            material.diffuse_scale = scalar(surface, "scale", 1.f, where);
            if (material.diffuse_scale < 0.f) fail(where, "diffuse scale must be nonnegative");
            if (surface.contains("transmittance_texture"))
                material.transmittance_texture = color_texture(surface, "transmittance_texture", where);
        }
        if (surface.contains("color_texture")) {
            const auto name = word(surface, "color_texture", where);
            const auto texture = color_texture(surface, "color_texture", where);
            if (image_names.contains(name))
                material.image_index = image_names.at(name);
            else if (checker_names.contains(name))
                material.checker_index = checker_names.at(name);
            else
                material.color_texture = texture;
        }
        if (surface.contains("roughness_texture"))
            material.roughness_texture = float_texture(surface, "roughness_texture", where);
        if (surface.contains("alpha_texture")) material.alpha_texture = float_texture(surface, "alpha_texture", where);
        if (surface.contains("normal_texture"))
            material.normal_texture = color_texture(surface, "normal_texture", where);
        if (surface.contains("bump_texture"))
            material.bump_texture = float_texture(surface, "bump_texture", where, false);
        if (material.normal_texture && material.bump_texture)
            fail(where, "choose either normal_texture or bump_texture");
        if (surface.contains("absorption"))
            material.absorption = color(surface.at("absorption"), where + "/absorption", false);
        const bool coated = type == "coateddiffuse" || type == "coatedconductor";
        const bool metal = type == "conductor" || type == "coatedconductor";
        material.roughness = scalar(surface, "roughness",
                                    metal || type == "dielectric" ? 0.f
                                    : coated                      ? .1f
                                                                  : .5f,
                                    where);
        material.ior = scalar(surface, "ior", 1.5f, where);
        material.thickness = scalar(surface, "thickness", coated ? .01f : 1.f, where);
        material.remap_roughness = flag(surface, "remap_roughness", true, where);
        if (surface.contains("u_roughness")) material.u_roughness = scalar(surface, "u_roughness", 0.f, where);
        if (surface.contains("v_roughness")) material.v_roughness = scalar(surface, "v_roughness", 0.f, where);
        for (auto value : {material.u_roughness, material.v_roughness})
            if (value && (*value < 0 || *value > 1)) fail(where, "axis roughness must be in [0,1]");
        if (surface.contains("u_roughness_texture"))
            material.u_roughness_texture = float_texture(surface, "u_roughness_texture", where);
        if (surface.contains("v_roughness_texture"))
            material.v_roughness_texture = float_texture(surface, "v_roughness_texture", where);
        material.mix_amount = scalar(surface, "amount", .5f, where);
        if (surface.contains("amount_texture")) material.mix_texture = float_texture(surface, "amount_texture", where);
        if (material.roughness < 0.f || material.roughness > 1.f) fail(where, "invalid roughness");
        if (material.ior <= 0.f) fail(where, "invalid index of refraction");
        if (material.thickness < 0.f) fail(where, "invalid thickness");
        if (type == "coatedconductor") {
            material.substrate_roughness = scalar(surface, "substrate_roughness", 0.f, where);
            if (material.substrate_roughness <= 0.f || material.substrate_roughness > 1.f)
                fail(where, "coated conductor requires a rough substrate in (0,1]");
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
            if (material.eta.x <= 0.f || material.eta.y <= 0.f || material.eta.z <= 0.f)
                fail(where + "/eta", "conductor eta must be positive");
            if (material.k.x < 0.f || material.k.y < 0.f || material.k.z < 0.f)
                fail(where + "/k", "conductor k must be nonnegative");
        }
        if (coated) {
            if (surface.contains("albedo"))
                material.layer_albedo = color(surface.at("albedo"), where + "/albedo", true);
            material.phase_g = scalar(surface, "g", 0.f, where);
            if (std::abs(material.phase_g) > 1.f) fail(where, "phase g must be in [-1,1]");
        }
        insert(material_names, material.name, scene.materials.size(), where);
        scene.materials.push_back(material);
    }
    for (const auto &surface : list(document, "surfaces", root)) {
        const auto where = root + "/surfaces/" + word(surface, "id", root + "/surfaces");
        auto &m = scene.materials[material_names.at(word(surface, "id", where))];
        if (m.kind == MaterialKind::Mix) {
            m.first_material = reference(material_names, word(surface, "first", where), where + "/first");
            m.second_material = reference(material_names, word(surface, "second", where), where + "/second");
        }
    }
    guarded([&] { (void)validate_material_graph(scene.materials); }, root + "/surfaces");
}

} // namespace sowilo::scene_io
