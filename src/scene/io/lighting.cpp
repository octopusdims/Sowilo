#include "scene/io/scene_parser.hpp"
#include "core/path.hpp"
#include "light/environment.hpp"
#include "assets/image_loader.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace sowilo::scene_io {
std::uint32_t SceneParser::receiver_light_links(const Json &record, const std::string &where) {
    std::uint32_t result{};
    for (const auto &name : list(record, "light_links", where))
        result |= 1u << reference(light_link_names, text(name, where + "/light_links"), where);
    return result;
}

void SceneParser::parse_lights() {
    for (const auto &name : list(document, "light_link_groups", root)) {
        if (light_link_names.size() == 32) fail(root, "at most 32 light-link groups are supported");
        insert(light_link_names, text(name, root + "/light_link_groups"), light_link_names.size(), root);
    }
    Names light_names;
    for (const auto &light : list(document, "lights", root)) {
        const auto where = root + "/lights/" + word(light, "id", root + "/lights");
        const auto type = word(light, "type", where);
        AnalyticLight value;
        value.name = word(light, "id", where);
        if (light.contains("light_link"))
            value.light_link_mask = 1u << reference(light_link_names, word(light, "light_link", where), where);
        if (type == "point")
            fields(light, {"id", "type", "position", "intensity", "light_link"}, where);
        else if (type == "spot") {
            fields(light, {"id", "type", "position", "direction", "intensity", "inner_angle", "outer_angle", "light_link"}, where);
            value.kind = AnalyticLightKind::Spot;
            value.inner_angle = scalar(light, "inner_angle", 20.f, where);
            value.outer_angle = scalar(light, "outer_angle", 30.f, where);
        } else if (type == "directional" || type == "distant") {
            fields(light, {"id", "type", "direction", "irradiance", "light_link"}, where);
            value.kind = AnalyticLightKind::Directional;
        } else
            fail(where, "unsupported light type '" + type + "'");
        if (value.kind != AnalyticLightKind::Directional)
            value.position =
                vec3(required(light, "position", where), where + "/position") * scene.source_meters_per_unit;
        if (value.kind != AnalyticLightKind::Point)
            value.direction = vec3(required(light, "direction", where), where + "/direction");
        const auto quantity = value.kind == AnalyticLightKind::Directional ? "irradiance" : "intensity";
        const auto &intensity = required(light, quantity, where);
        if (intensity.is_object()) {
            value.intensity = {};
            value.intensity_spectrum = spectral_curve(intensity, where + "/" + quantity);
        } else
            value.intensity = vec3(intensity, where + "/" + quantity);
        guarded([&] { validate_analytic_light(value); }, where);
        insert(light_names, value.name, scene.lights.size(), where);
        scene.lights.push_back(std::move(value));
    }
}

void SceneParser::parse_emitters() {
    for (const auto &emitter : list(document, "area_emitters", root)) {
        const auto where = root + "/area_emitters";
        fields(emitter, {"id", "type", "radiance", "double_sided", "light_link"}, where);
        if (word(emitter, "type", where) != "area") fail(where, "only area emitter is supported");
        AreaEmitter value{.name = word(emitter, "id", where),
                          .double_sided = flag(emitter, "double_sided", false, where)};
        if (emitter.contains("light_link"))
            value.light_link_mask = 1u << reference(light_link_names, word(emitter, "light_link", where), where);
        const auto &radiance = required(emitter, "radiance", where);
        if (radiance.is_object())
            value.radiance_spectrum = spectral_curve(radiance, where + "/radiance");
        else
            value.radiance = color(radiance, where + "/radiance", false);
        insert(emitter_names, value.name, scene.emitters.size(), where);
        scene.emitters.push_back(std::move(value));
    }
}

void SceneParser::parse_environment() {
    const auto parse = [&](const char *name) -> std::optional<Environment> {
        if (!document.contains(name)) return std::nullopt;
        const auto &environment = document.at(name);
        const auto where = root + "/" + name;
        fields(environment, {"type", "filename", "scale", "rotation", "projection"}, where);
        if (word(environment, "type", where) != "image") fail(where, "only image environment is supported");
        Environment value;
        value.source_path = asset_path(source, required(environment, "filename", where), where + "/filename");
        const auto projection = environment.contains("projection") ? word(environment, "projection", where) : "latlong";
        if (projection != "latlong" && projection != "equal_area")
            fail(where, "projection must be latlong or equal_area");
        value.projection =
            projection == "equal_area" ? EnvironmentProjection::EqualArea : EnvironmentProjection::LatLong;
        value.image = load_radiance_image(value.source_path);
        if (environment.contains("scale")) value.scale = color(environment.at("scale"), where + "/scale", false);
        if (environment.contains("rotation"))
            value.rotation = array<9>(environment.at("rotation"), where + "/rotation");
        guarded([&] { validate_environment(value); }, where);
        return value;
    };
    scene.environment = parse("environment");
    scene.camera_environment = parse("camera_environment");
}

} // namespace sowilo::scene_io
