#include "scene/io/scene_parser.hpp"
#include <limits>

namespace sowilo::scene_io {
void SceneParser::parse_camera() {
    const auto &camera = required(document, "camera", root);
    const auto camera_where = root + "/camera";
    fields(camera,
           {"type", "origin", "target", "up", "fov", "horizontal_flip", "screen_window", "lens_radius",
            "focal_distance", "medium", "scale", "shutter_open", "shutter_close", "velocity"},
           camera_where);
    const auto camera_type = word(camera, "type", camera_where);
    if (camera_type == "orthographic")
        scene.camera.kind = CameraKind::Orthographic;
    else if (camera_type == "panorama" || camera_type == "spherical")
        scene.camera.kind = CameraKind::Panorama;
    else if (camera_type != "pinhole" && camera_type != "perspective")
        fail(camera_where, "unsupported camera type");
    scene.camera.orthographic_scale = scalar(camera, "scale", 2.f, camera_where) * scene.source_meters_per_unit;
    scene.camera.shutter_open = scalar(camera, "shutter_open", 0.f, camera_where);
    scene.camera.shutter_close = scalar(camera, "shutter_close", 0.f, camera_where);
    if (camera.contains("velocity"))
        scene.camera.velocity = vec3(camera.at("velocity"), camera_where + "/velocity") * scene.source_meters_per_unit;
    scene.camera.position =
        vec3(required(camera, "origin", camera_where), camera_where + "/origin") * scene.source_meters_per_unit;
    scene.camera.target =
        vec3(required(camera, "target", camera_where), camera_where + "/target") * scene.source_meters_per_unit;
    if (camera.contains("up")) scene.camera.up = vec3(camera.at("up"), camera_where + "/up");
    scene.camera.fov_degrees = scalar(camera, "fov", 45.f, camera_where);
    scene.camera.horizontal_flip = flag(camera, "horizontal_flip", false, camera_where);
    if (camera.contains("screen_window"))
        scene.camera.screen_window = array<4>(camera.at("screen_window"), camera_where + "/screen_window");
    scene.camera.lens_radius = scalar(camera, "lens_radius", 0.f, camera_where) * scene.source_meters_per_unit;
    scene.camera.focal_distance = scalar(camera, "focal_distance", 1e6f, camera_where) * scene.source_meters_per_unit;
    if (camera_type == "pinhole" && scene.camera.lens_radius != 0.f)
        fail(camera_where, "pinhole camera requires zero lens radius");
    guarded([&] { validate_camera(scene.camera); }, camera_where);
}

void SceneParser::parse_film() {
    if (document.contains("film")) {
        const auto &film = document.at("film");
        const auto where = root + "/film";
        fields(film, {"resolution", "iso", "white_balance", "max_component", "filter"}, where);
        if (film.contains("filter")) {
            const auto &filter = film.at("filter");
            fields(filter, {"type", "radius", "alpha", "b", "c"}, where + "/filter");
            const auto type = word(filter, "type", where + "/filter");
            auto &f = scene.film.filter;
            if (type == "box")
                f.kind = FilterKind::Box;
            else if (type == "tent")
                f.kind = FilterKind::Tent;
            else if (type == "gaussian")
                f.kind = FilterKind::Gaussian;
            else if (type == "mitchell")
                f.kind = FilterKind::Mitchell;
            else
                fail(where + "/filter", "unsupported filter type");
            f.radius = scalar(filter, "radius", type == "box" ? .5f : type == "tent" ? 1.f : 2.f, where);
            f.alpha = scalar(filter, "alpha", 2.f, where);
            f.b = scalar(filter, "b", 1.f / 3.f, where);
            f.c = scalar(filter, "c", 1.f / 3.f, where);
        }
        scene.film.iso = scalar(film, "iso", 100.f, where);
        scene.film.white_balance = scalar(film, "white_balance", 0.f, where);
        scene.film.max_component = scalar(film, "max_component", std::numeric_limits<float>::infinity(), where);
        if (film.contains("resolution")) {
            const auto &resolution = film.at("resolution");
            if (!resolution.is_array() || resolution.size() != 2) fail(where, "resolution requires [width,height]");
            std::array<std::uint32_t, 2> size{};
            for (unsigned i = 0; i < 2; ++i) {
                if (!resolution[i].is_number_integer() || resolution[i] < 1 ||
                    resolution[i] > std::numeric_limits<std::uint32_t>::max())
                    fail(where, "resolution requires positive uint32 dimensions");
                size[i] = resolution[i].get<std::uint32_t>();
            }
            scene.film.resolution = size;
        }
        guarded([&] { validate_film(scene.film); }, where);
    }
}
} // namespace sowilo::scene_io
