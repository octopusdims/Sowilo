#include "scene/io/scene_parser.hpp"
#include "core/path.hpp"
#include "light/environment.hpp"
#include "texture/image_loader.hpp"
#include <cmath>
#include <stdexcept>

namespace sowilo::scene_io {
void SceneParser::parse_lights() {
    Names light_names;
    for (const auto &light : list(document, "lights", root)) {
        const auto where = root + "/lights/" + word(light, "id", root + "/lights");
        const auto type = word(light, "type", where);
        AnalyticLight value;
        value.name = word(light, "id", where);
        if (type == "point")
            fields(light, {"id", "type", "position", "intensity"}, where);
        else if (type == "spot") {
            fields(light, {"id", "type", "position", "direction", "intensity", "inner_angle", "outer_angle"}, where);
            value.kind = AnalyticLightKind::Spot;
            value.inner_angle = scalar(light, "inner_angle", 20.f, where);
            value.outer_angle = scalar(light, "outer_angle", 30.f, where);
        } else if (type == "directional" || type == "distant") {
            fields(light, {"id", "type", "direction", "irradiance"}, where);
            value.kind = AnalyticLightKind::Directional;
        } else
            fail(where, "unsupported light type '" + type + "'");
        if (value.kind != AnalyticLightKind::Directional)
            value.position =
                vec3(required(light, "position", where), where + "/position") * scene.source_meters_per_unit;
        if (value.kind != AnalyticLightKind::Point)
            value.direction = vec3(required(light, "direction", where), where + "/direction");
        const auto quantity = value.kind == AnalyticLightKind::Directional ? "irradiance" : "intensity";
        value.intensity = vec3(required(light, quantity, where), where + "/" + quantity);
        guarded([&] { validate_analytic_light(value); }, where);
        insert(light_names, value.name, scene.lights.size(), where);
        scene.lights.push_back(value);
    }
}

void SceneParser::parse_emitters() {
    for (const auto &emitter : list(document, "area_emitters", root)) {
        const auto where = root + "/area_emitters";
        fields(emitter, {"id", "type", "radiance", "double_sided"}, where);
        if (word(emitter, "type", where) != "area") fail(where, "only area emitter is supported");
        AreaEmitter value{word(emitter, "id", where),
                          color(required(emitter, "radiance", where), where + "/radiance", false),
                          flag(emitter, "double_sided", false, where)};
        insert(emitter_names, value.name, scene.emitters.size(), where);
        scene.emitters.push_back(value);
    }
}

void SceneParser::parse_environment() {
    if (document.contains("environment")) {
        const auto &environment = document.at("environment");
        const auto where = root + "/environment";
        fields(environment, {"type", "filename", "scale", "rotation", "projection"}, where);
        if (word(environment, "type", where) != "image") fail(where, "only image environment is supported");
        Environment value;
        value.source_path = asset_path(source, required(environment, "filename", where), where + "/filename");
        value.image = load_radiance_image(value.source_path);
        try {
            validate_environment_radiance(value.image);
        } catch (const std::invalid_argument &error) {
            fail(utf8_path(value.source_path), error.what());
        }
        const auto projection = environment.contains("projection") ? word(environment, "projection", where) : "latlong";
        if (projection != "latlong" && projection != "equal_area")
            fail(where, "projection must be latlong or equal_area");
        value.projection =
            projection == "equal_area" ? EnvironmentProjection::EqualArea : EnvironmentProjection::LatLong;
        if (environment.contains("scale")) value.scale = color(environment.at("scale"), where + "/scale", false);
        if (environment.contains("rotation"))
            value.rotation = array<9>(environment.at("rotation"), where + "/rotation");
        auto column = [&](unsigned c) { return Vec3{value.rotation[c], value.rotation[c + 3], value.rotation[c + 6]}; };
        const Vec3 a = column(0), b = column(1), c = column(2);
        if (std::abs(dot(a, a) - 1.f) > 1e-4f || std::abs(dot(b, b) - 1.f) > 1e-4f ||
            std::abs(dot(c, c) - 1.f) > 1e-4f || std::abs(dot(a, b)) > 1e-4f || std::abs(dot(b, c)) > 1e-4f ||
            std::abs(dot(c, a)) > 1e-4f)
            fail(where + "/rotation", "environment basis must be orthonormal");
        scene.environment = std::move(value);
    }
}

} // namespace sowilo::scene_io
