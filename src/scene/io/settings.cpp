#include "scene/io/scene_parser.hpp"
#include "core/render_settings.hpp"
#include <limits>

namespace sowilo::scene_io {
namespace {
template <typename T, std::size_t N>
T json_choice(const Json &object, const char *key, const std::array<Choice<T>, N> &choices, const std::string &where) {
    const auto name = word(object, key, where);
    for (const auto &choice : choices)
        if (choice.name == name) return choice.value;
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
} // namespace

void SceneParser::parse_integrator() {
    const auto &integrator = required(document, "integrator", root);
    const auto where = root + "/integrator";
    fields(integrator,
           {"type",
            "spp",
            "depth",
            "seed",
            "sampler",
            "light_sampler",
            "mnee",
            "manifold_seed_points",
            "manifold_method",
            "sms_trial_batch",
            "manifold_statistics",
            "transmittance",
            "ray_steps",
            "series_order",
            "volume_sampling",
            "volume_direct_sampling",
            "volume_direction_guide",
            "volume_statistics",
            "volume_guide_rate",
            "volume_guide",
            "volume_quadrature",
            "volume_control",
            "volume_control_resolution",
            "volume_control_grid"},
           where);
    if (word(integrator, "type", where) != "path") fail(where, "only path integrator is supported");
    auto &settings = scene.settings;
    if (integrator.contains("spp")) {
        const auto spp = json_uint(integrator, "spp", where, false);
        if (spp > std::numeric_limits<std::uint32_t>::max()) fail(where + "/spp", "spp exceeds uint32");
        scene.spp = static_cast<std::uint32_t>(spp);
    }
    if (integrator.contains("depth")) {
        const auto depth = json_uint(integrator, "depth", where, true);
        if (depth > 1024) fail(where + "/depth", "must not exceed 1024");
        settings.depth = static_cast<std::uint32_t>(depth);
    }
    if (integrator.contains("seed")) settings.seed = json_uint(integrator, "seed", where, true);
    if (integrator.contains("sampler")) settings.sampler = json_choice(integrator, "sampler", sampler_choices, where);
    if (integrator.contains("light_sampler"))
        settings.light_sampler = json_choice(integrator, "light_sampler", light_sampler_choices, where);
    if (integrator.contains("mnee")) settings.mnee = flag(integrator, "mnee", false, where);
    if (integrator.contains("manifold_statistics"))
        settings.manifold_statistics = flag(integrator, "manifold_statistics", false, where);
    if (integrator.contains("manifold_method")) {
        settings.manifold_method = json_choice(integrator, "manifold_method", manifold_method_choices, where);
        settings.mnee = true;
    }
    if (integrator.contains("sms_trial_batch")) {
        const auto count = json_uint(integrator, "sms_trial_batch", where, false);
        if (count > 64u) fail(where + "/sms_trial_batch", "must be in 1..64");
        settings.sms_trial_batch = static_cast<std::uint32_t>(count);
    }
    if (integrator.contains("manifold_seed_points")) {
        const auto count = json_uint(integrator, "manifold_seed_points", where, false);
        if (count > 4096u) fail(where + "/manifold_seed_points", "must be in 1..4096");
        settings.manifold_seed_points = static_cast<std::uint32_t>(count);
    }
    if (integrator.contains("transmittance"))
        settings.transmittance = json_choice(integrator, "transmittance", transmittance_choices, where);
    if (integrator.contains("ray_steps")) {
        const auto steps = json_uint(integrator, "ray_steps", where, false);
        if (steps > std::numeric_limits<std::uint32_t>::max()) fail(where + "/ray_steps", "ray_steps exceeds uint32");
        settings.ray_marching_steps = static_cast<std::uint32_t>(steps);
    }
    if (integrator.contains("series_order"))
        settings.series_order = json_choice(integrator, "series_order", series_order_choices, where);
    if (integrator.contains("volume_sampling"))
        settings.volume_sampling = json_choice(integrator, "volume_sampling", volume_sampling_choices, where);
    if (integrator.contains("volume_direct_sampling"))
        settings.volume_direct_sampling =
            json_choice(integrator, "volume_direct_sampling", volume_direct_sampling_choices, where);
    if (integrator.contains("volume_direction_guide"))
        settings.volume_direction_guide =
            json_choice(integrator, "volume_direction_guide", volume_direction_guide_choices, where);
    if (integrator.contains("volume_statistics"))
        settings.volume_statistics = flag(integrator, "volume_statistics", false, where);
    if (integrator.contains("volume_guide_rate")) {
        const auto rate = json_uint(integrator, "volume_guide_rate", where, false);
        if (rate > std::numeric_limits<std::uint32_t>::max())
            fail(where + "/volume_guide_rate", "volume_guide_rate exceeds uint32");
        settings.functional.guide_rate = static_cast<std::uint32_t>(rate);
    }
    if (integrator.contains("volume_guide"))
        settings.functional.guide = json_choice(integrator, "volume_guide", functional_guide_choices, where);
    if (integrator.contains("volume_quadrature")) {
        const auto samples = json_uint(integrator, "volume_quadrature", where, false);
        if (samples > std::numeric_limits<std::uint32_t>::max())
            fail(where + "/volume_quadrature", "volume_quadrature exceeds uint32");
        settings.functional.quadrature_samples = static_cast<std::uint32_t>(samples);
    }
    if (integrator.contains("volume_control"))
        settings.volume_control.kind = json_choice(integrator, "volume_control", volume_control_choices, where);
    if (integrator.contains("volume_control_resolution")) {
        const auto resolution = json_uint(integrator, "volume_control_resolution", where, false);
        if (resolution > 128 || (resolution & (resolution - 1)))
            fail(where + "/volume_control_resolution", "must be a power of two from 1 to 128");
        settings.volume_control.resolution = static_cast<std::uint32_t>(resolution);
    }
    if (integrator.contains("volume_control_grid"))
        settings.volume_control.grid =
            json_choice(integrator, "volume_control_grid", volume_control_grid_choices, where);
    if (settings.volume_control.grid == VolumeControlGrid::Voxel8 && settings.volume_control.resolution)
        fail(where, "voxel8 fixes cell size; omit volume_control_resolution");
    guarded([&] { validate_volume_direct_sampling(settings); }, where);
}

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
        fields(film,
               {"resolution", "iso", "white_balance", "max_component", "filter", "file", "tone", "exposure", "aovs"},
               where);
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
        if (film.contains("file")) {
            const auto name = text(film.at("file"), where + "/file");
            if (name.empty()) fail(where + "/file", "expected a file path");
            std::filesystem::path path{std::u8string{name.begin(), name.end()}};
            if (path.is_relative()) path = source.parent_path() / path;
            scene.output_file = std::filesystem::absolute(path).lexically_normal();
        }
        if (film.contains("tone")) {
            const auto tone = word(film, "tone", where);
            if (tone == "standard")
                scene.display.mapping = ToneMapping::Standard;
            else if (tone == "reinhard")
                scene.display.mapping = ToneMapping::Reinhard;
            else
                fail(where + "/tone", "must be standard or reinhard");
        }
        if (film.contains("exposure")) scene.display.exposure_ev = scalar(film, "exposure", 0.f, where);
        if (film.contains("aovs")) {
            const auto &aovs = film.at("aovs");
            if (!aovs.is_array()) fail(where + "/aovs", "expected an array of aov names");
            for (const auto &name : aovs) {
                const auto value = text(name, where + "/aovs");
                bool found = false;
                for (unsigned n = 0; n < aov_names.size(); ++n)
                    if (value == aov_names[n]) {
                        scene.aovs |= 1u << n;
                        found = true;
                    }
                if (!found) fail(where + "/aovs", "accepts shadow, ng, ns, ns-raw");
            }
        }
        guarded([&] { validate_film(scene.film); }, where);
    }
}
} // namespace sowilo::scene_io
