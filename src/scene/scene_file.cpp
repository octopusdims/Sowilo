#include "scene/scene.hpp"
#include "scene/io/scene_parser.hpp"
#include "surface/material_graph.hpp"
#include <utility>

namespace sowilo::scene_io {
HostScene SceneParser::parse() {
    fields(document,
           {"format",
            "format_version",
            "meters_per_unit",
            "integrator",
            "environment_medium",
            "meta",
            "camera",
            "film",
            "textures",
            "surfaces",
            "volume_fields",
            "volume_materials",
            "media",
            "volumes",
            "geometry",
            "instances",
            "area_emitters",
            "lights",
            "environment",
            "camera_environment",
            "point_instance_batches",
            "light_link_groups"},
           root);
    if (word(document, "format", root) != "sowilo.scene") fail(root + "/format", "expected sowilo.scene");
    scene.source_path = source;
    scene.source_meters_per_unit = scalar(document, "meters_per_unit", 1.f, root);
    if (!(scene.source_meters_per_unit > 0.f)) fail(root + "/meters_per_unit", "must be positive");
    parse_integrator();
    parse_camera();
    parse_film();
    parse_volume_materials();
    parse_media();
    parse_volumes();
    parse_lights();
    parse_textures();
    const auto material_graph = parse_materials();
    parse_emitters();
    parse_geometry();
    parse_instances(material_graph);
    parse_environment();
    return std::move(scene);
}
} // namespace sowilo::scene_io

namespace sowilo {
HostScene load_scene(const std::filesystem::path &path, StartupMetrics *metrics) {
    const auto source = std::filesystem::absolute(path).lexically_normal();
    const auto root = utf8_path(source);
    const auto document = scene_io::read_document(source, root, metrics);
    return scene_io::SceneParser{document, source, root, metrics}.parse();
}
} // namespace sowilo
