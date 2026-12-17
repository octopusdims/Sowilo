#include "scene/io/scene_parser.hpp"
#include "scene/render_settings.hpp"
#include <cmath>
#include <limits>
#include <string>

namespace sowilo::scene_io {
namespace {
template <typename T, std::size_t N>
T json_choice(const Json &object, const char *key, const std::array<Choice<T>, N> &choices, const std::string &where) {
    const auto name = word(object, key, where);
    if (const auto value = choice_from_name(name, choices)) return *value;
    fail(where + "/" + key, "unsupported value");
}
std::uint64_t json_uint(const Json &object, const char *key, const std::string &where, bool zero) {
    const auto item = where + "/" + key;
    const auto &value = object.at(key);
    if (!value.is_number_integer() || value < 0) fail(item, "expected an unsigned integer");
    const auto wide = value.get<std::uint64_t>();
    if (!zero && wide == 0) fail(item, "expected a positive integer");
    return wide;
}
FilterSettings parse_filter(const Json &filter, const std::string &where) {
    fields(filter, {"type", "radius", "alpha", "b", "c"}, where);
    const auto type = word(filter, "type", where);
    FilterSettings result;
    if (type == "box")
        result.kind = FilterKind::Box;
    else if (type == "tent")
        result.kind = FilterKind::Tent;
    else if (type == "gaussian")
        result.kind = FilterKind::Gaussian;
    else if (type == "mitchell")
        result.kind = FilterKind::Mitchell;
    else
        fail(where, "unsupported filter type");
    result.radius = scalar(filter, "radius", type == "box" ? .5f : type == "tent" ? 1.f : 2.f, where);
    result.alpha = scalar(filter, "alpha", 2.f, where);
    result.b = scalar(filter, "b", 1.f / 3.f, where);
    result.c = scalar(filter, "c", 1.f / 3.f, where);
    guarded([&] { validate_filter(result); }, where);
    return result;
}
} // namespace

void SceneParser::parse_integrator() {
    const auto &integrator = required(document, "integrator", root);
    const auto where = root + "/integrator";
    fields(integrator,
           {"type", "spp", "depth", "seed", "sampler", "light_sampler", "transmittance", "volume_statistics",
            "color_mode", "volume_multiple_scattering", "mnee", "photons_per_iteration", "initial_radius", "sppm_alpha"},
           where);
    auto &settings = scene.settings;
    settings.integrator = json_choice(integrator, "type", integrator_choices, where);
    if (settings.integrator != IntegratorKind::Sppm &&
        (integrator.contains("photons_per_iteration") || integrator.contains("initial_radius") ||
         integrator.contains("sppm_alpha")))
        fail(where, "photons_per_iteration, initial_radius and sppm_alpha require type sppm");
    if (integrator.contains("photons_per_iteration")) {
        const auto photons = json_uint(integrator, "photons_per_iteration", where, false);
        if (photons > std::numeric_limits<std::uint32_t>::max())
            fail(where + "/photons_per_iteration", "exceeds uint32");
        settings.photons_per_iteration = static_cast<std::uint32_t>(photons);
    }
    if (integrator.contains("initial_radius")) {
        settings.initial_radius = scalar(integrator, "initial_radius", 0.f, where) * scene.source_meters_per_unit;
        if (!std::isfinite(settings.initial_radius) || settings.initial_radius <= 0.f)
            fail(where + "/initial_radius", "must be finite and positive in metres");
    }
    if (integrator.contains("sppm_alpha")) {
        settings.sppm_alpha = scalar(integrator, "sppm_alpha", 0.f, where);
        if (!(settings.sppm_alpha > 0.f && settings.sppm_alpha < 1.f)) fail(where + "/sppm_alpha", "must be in (0, 1)");
    }
    if (integrator.contains("spp")) {
        const auto spp = json_uint(integrator, "spp", where, false);
        if (spp > std::numeric_limits<std::uint32_t>::max()) fail(where + "/spp", "spp exceeds uint32");
        scene.spp = static_cast<std::uint32_t>(spp);
    }
    if (integrator.contains("depth")) {
        const auto depth = json_uint(integrator, "depth", where, true);
        guarded([&] { validate_configured_path_depth(depth); }, where + "/depth");
        settings.depth = static_cast<std::uint32_t>(depth);
    }
    if (integrator.contains("seed")) settings.seed = json_uint(integrator, "seed", where, true);
    if (integrator.contains("sampler")) settings.sampler = json_choice(integrator, "sampler", sampler_choices, where);
    if (integrator.contains("light_sampler"))
        settings.light_sampler = json_choice(integrator, "light_sampler", light_sampler_choices, where);

    if (integrator.contains("transmittance"))
        settings.transmittance = json_choice(integrator, "transmittance", transmittance_choices, where);

    if (integrator.contains("volume_statistics"))
        settings.volume_statistics = flag(integrator, "volume_statistics", false, where);
    settings.mnee = flag(integrator, "mnee", false, where);
    if (settings.mnee && settings.integrator != IntegratorKind::Path)
        fail(where + "/mnee", "MNEE requires integrator type path");
    settings.volume_multiple_scattering = flag(integrator, "volume_multiple_scattering", true, where);
    if (integrator.contains("color_mode"))
        settings.color_mode = json_choice(integrator, "color_mode", color_mode_choices, where);
}

void SceneParser::parse_camera() {
    const auto &camera = required(document, "camera", root);
    const auto camera_where = root + "/camera";
    fields(camera,
           {"type", "origin", "target", "up", "fov", "horizontal_flip", "screen_window", "lens_radius",
            "focal_distance", "medium", "scale", "shutter_open", "shutter_close", "velocity", "clipping_range"},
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
    if (camera.contains("clipping_range")) {
        auto range = array<2>(camera.at("clipping_range"), camera_where + "/clipping_range");
        for (auto &distance : range) distance *= scene.source_meters_per_unit;
        scene.camera.clipping_range = range;
    }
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
        fields(film,
               {"resolution", "iso", "white_balance", "max_component", "filter", "file", "tone", "exposure", "aovs"},
               where);
        if (film.contains("filter")) scene.film.filter = parse_filter(film.at("filter"), where + "/filter");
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
        if (film.contains("file")) {
            const auto name = text(film.at("file"), where + "/file");
            if (name.empty()) fail(where + "/file", "expected a file path");
            std::filesystem::path path{std::u8string{name.begin(), name.end()}};
            if (path.is_relative()) path = source.parent_path() / path;
            scene.output_file = std::filesystem::absolute(path).lexically_normal();
        }
        if (film.contains("tone")) {
            const auto tone = tone_mapping_from_name(word(film, "tone", where));
            if (!tone) fail(where + "/tone", "must be standard or reinhard");
            scene.display.mapping = *tone;
        }
        if (film.contains("exposure")) scene.display.exposure_ev = scalar(film, "exposure", 0.f, where);
        if (film.contains("aovs")) {
            const auto &aovs = film.at("aovs");
            if (!aovs.is_array()) fail(where + "/aovs", "expected an array of aov names");
            for (const auto &name : aovs) {
                const auto value = text(name, where + "/aovs");
                const auto aov = aov_from_name(value);
                if (!aov) fail(where + "/aovs", "accepts shadow, ng, ns, ns-raw");
                scene.aovs |= aov_bit(*aov);
            }
        }
        guarded([&] { validate_film(scene.film); }, where);
    }
}
} // namespace sowilo::scene_io
