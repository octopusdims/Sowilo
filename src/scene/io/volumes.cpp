#include "scene/io/scene_parser.hpp"
#include "assets/vdb/loaders.hpp"
#include "medium/density_grid.hpp"
#include "medium/blackbody.hpp"
#include "medium/spectral_validation.hpp"
#include <set>

namespace sowilo::scene_io {
std::uint32_t SceneParser::medium_reference(const Json &value, const std::string &where) {
    return value.is_null() ? ~0u : reference(medium_names, text(value, where), where);
}

VolumeFieldRef SceneParser::volume_field(const Json &value, const std::string &where) {
    if (value.is_string()) return volume_field_definition(reference(volume_field_names, text(value, where), where));
    if (value.is_number()) return field_constant(number(value, where));
    if (value.is_array()) return field_constant(vec3(value, where));
    fail(where, "expected volume field reference, scalar or RGB constant");
}

std::shared_ptr<const DensityGrid> SceneParser::density_asset(const std::filesystem::path &path,
                                                              const std::string &name, const std::string &where) {
    const bool nano = nano_vdb_grid(path, where);
    auto &asset = density_grids[{path, name}];
    guarded<std::exception>(
        [&] {
            if (!asset)
                asset = make_density_grid(nano ? load_nvdb_grid(path, name) : load_vdb_grid(path, name));
        },
        where);
    field_assets[{path, name}] = std::static_pointer_cast<const FieldAsset>(asset);
    return asset;
}

void SceneParser::preload_shared_density_fields() {
    // Field parsing precedes material/media parsing. If a named attribute
    // also has a density-like role, import that role once first and bind the
    // attribute to its FieldAsset base. Ordinary attributes keep no hierarchy.
    std::set<std::pair<std::filesystem::path, std::string>> attribute_grids;
    for (const auto &definition : list(document, "volume_fields", root)) {
        if (!definition.is_object() || !definition.contains("type") || definition.at("type") != "grid") continue;
        const auto where = root + "/volume_fields/" + word(definition, "id", root + "/volume_fields");
        const auto path = asset_path(source, required(definition, "filename", where), where + "/filename");
        const auto name = definition.contains("grid") ? word(definition, "grid", where) : "density";
        attribute_grids.emplace(path, name);
    }
    if (attribute_grids.empty()) return;
    for (const auto &medium : list(document, "media", root)) {
        if (!medium.is_object() || !medium.contains("filename") || !medium.contains("type")) continue;
        const bool density = medium.at("type") == "grid";
        const bool independent = medium.at("type") == "homogeneous" && medium.contains("material");
        if (!density && !independent) continue;
        const auto where = root + "/media";
        const auto path = asset_path(source, medium.at("filename"), where + "/filename");
        auto preload = [&](const std::string &name) {
            if (attribute_grids.contains({path, name})) (void)density_asset(path, name, where);
        };
        if (density) preload(medium.contains("grid") ? word(medium, "grid", where) : "density");
        for (const auto key : {"emission_grid", "temperature_grid"})
            if (medium.contains(key)) preload(word(medium, key, where));
    }
}

VolumeFieldRef SceneParser::volume_field_definition(std::uint32_t index) {
    const auto &definition = document.at("volume_fields")[index];
    const auto where = root + "/volume_fields/" + word(definition, "id", root + "/volume_fields");
    if (volume_field_states[index] == 2) return scene.volume_fields[index];
    if (volume_field_states[index] == 1) fail(where, "cycle in volume field references");
    if (volume_field_depth >= volume_field_node_limit) fail(where, "volume field graph exceeds 64 nodes");
    ++volume_field_depth;
    volume_field_states[index] = 1;
    const auto type = word(definition, "type", where);
    VolumeFieldRef result;
    if (type == "constant") {
        fields(definition, {"id", "type", "value"}, where);
        const auto &value = required(definition, "value", where);
        if (value.is_string()) fail(where + "/value", "constant requires a scalar or RGB value");
        result = volume_field(value, where + "/value");
    } else if (type == "grid") {
        fields(definition,
               {"id", "type", "filename", "grid", "matrix", "translate", "scale", "rotate_x", "rotate_y", "rotate_z"},
               where);
        const auto path = asset_path(source, required(definition, "filename", where), where + "/filename");
        const bool nano = nano_vdb_grid(path, where);
        const auto name = definition.contains("grid") ? word(definition, "grid", where) : "density";
        auto &asset = field_assets[{path, name}];
        if (!asset)
            asset = guarded<std::exception>(
                [&] { return nano ? load_nvdb_field(path, name) : load_vdb_field(path, name); }, where);
        // The field transform is in region-local source units. The
        // region, including meters_per_unit, supplies world placement.
        const auto matrix = transform(definition, where);
        result = guarded<std::exception>([&] { return field_grid({asset, matrix}); }, where);
    } else if (type == "remap") {
        fields(definition, {"id", "type", "input", "scale", "offset"}, where);
        const auto input = volume_field(required(definition, "input", where), where + "/input");
        const auto scale = scalar(definition, "scale", 1.f, where);
        const auto offset = scalar(definition, "offset", 0.f, where);
        result = guarded<std::exception>([&] { return field_remap(input, scale, offset); }, where);
    } else if (type == "scalar_ramp" || type == "color_ramp") {
        fields(definition, {"id", "type", "input", "points"}, where);
        const auto input = volume_field(required(definition, "input", where), where + "/input");
        const auto &points = required(definition, "points", where);
        if (!points.is_array()) fail(where + "/points", "expected array");
        if (type == "scalar_ramp") {
            std::vector<ScalarRampPoint> ramp;
            for (std::size_t i = 0; i != points.size(); ++i) {
                const auto at = where + "/points/" + std::to_string(i);
                fields(points[i], {"position", "value"}, at);
                ramp.push_back({number(required(points[i], "position", at), at + "/position"),
                                number(required(points[i], "value", at), at + "/value")});
            }
            result = guarded<std::exception>([&] { return field_scalar_ramp(input, std::move(ramp)); }, where);
        } else {
            std::vector<ColorRampPoint> ramp;
            for (std::size_t i = 0; i != points.size(); ++i) {
                const auto at = where + "/points/" + std::to_string(i);
                fields(points[i], {"position", "value"}, at);
                ramp.push_back({number(required(points[i], "position", at), at + "/position"),
                                vec3(required(points[i], "value", at), at + "/value")});
            }
            result = guarded<std::exception>([&] { return field_color_ramp(input, std::move(ramp)); }, where);
        }
    } else if (type == "rgb") {
        fields(definition, {"id", "type", "r", "g", "b"}, where);
        const auto r = volume_field(required(definition, "r", where), where + "/r");
        const auto g = volume_field(required(definition, "g", where), where + "/g");
        const auto b = volume_field(required(definition, "b", where), where + "/b");
        result = guarded<std::exception>([&] { return field_rgb(r, g, b); }, where);
    } else
        fail(where + "/type", "unsupported volume field type '" + type + "'");
    volume_field_states[index] = 2;
    --volume_field_depth;
    return scene.volume_fields[index] = std::move(result);
}

void SceneParser::parse_volume_materials() {
    const auto &definitions = list(document, "volume_fields", root);
    for (const auto &definition : definitions)
        insert(volume_field_names, word(definition, "id", root + "/volume_fields"), volume_field_names.size(),
               root + "/volume_fields");
    scene.volume_fields.resize(definitions.size());
    volume_field_states.resize(definitions.size());
    preload_shared_density_fields();
    for (std::uint32_t i = 0; i < definitions.size(); ++i) (void)volume_field_definition(i);

    for (const auto &definition : list(document, "volume_materials", root)) {
        const auto where = root + "/volume_materials/" + word(definition, "id", root + "/volume_materials");
        fields(definition, {"id", "extinction", "albedo", "anisotropy", "phase"}, where);
        auto material = std::make_shared<MediumMaterial>();
        material->name = word(definition, "id", where);
        const auto &extinction_value = required(definition, "extinction", where);
        if (extinction_value.is_object() && extinction_value.contains("samples"))
            material->extinction_spectrum = spectral_curve(extinction_value, where + "/extinction");
        else {
            const auto extinction = volume_field(extinction_value, where + "/extinction");
            if (extinction->type != VolumeFieldType::Color)
                fail(where + "/extinction", "requires an RGB volume field or spectrum");
            if (extinction->lower[0] < 0.f || extinction->lower[1] < 0.f || extinction->lower[2] < 0.f)
                fail(where + "/extinction", "extinction must stay nonnegative");
            material->extinction = extinction->constant() ? extinction->constant_value() : extinction->upper;
            if (!extinction->constant()) material->extinction_field = extinction;
        }
        if (definition.contains("albedo")) {
            const auto &albedo = definition.at("albedo");
            if (albedo.is_object() && albedo.contains("samples")) {
                material->albedo_spectrum = spectral_curve(albedo, where + "/albedo");
                if (spectral_curve_maximum(*material->albedo_spectrum) > 1.f)
                    fail(where + "/albedo", "volume albedo must stay in [0,1]");
            } else
                material->albedo = volume_field(albedo, where + "/albedo");
        }
        if (material->albedo->type != VolumeFieldType::Color) fail(where + "/albedo", "requires an RGB volume field");
        const auto a = material->albedo;
        if (a->lower[0] < 0.f || a->lower[1] < 0.f || a->lower[2] < 0.f || a->upper[0] > 1.f || a->upper[1] > 1.f ||
            a->upper[2] > 1.f)
            fail(where + "/albedo", "volume albedo must stay in [0,1]");
        if (definition.contains("anisotropy"))
            material->anisotropy = volume_field(definition.at("anisotropy"), where + "/anisotropy");
        if (material->anisotropy->type != VolumeFieldType::Scalar)
            fail(where + "/anisotropy", "requires a scalar volume field");
        if (!valid_phase_asymmetry(material->anisotropy->lower[0]) ||
            !valid_phase_asymmetry(material->anisotropy->upper[0]))
            fail(where + "/anisotropy", "must stay strictly between -1 and 1");
        if (definition.contains("phase")) {
            if (definition.contains("anisotropy")) fail(where + "/phase", "cannot combine phase with anisotropy");
            const auto &value = definition.at("phase");
            const auto phase_where = where + "/phase";
            const auto type = word(value, "type", phase_where);
            auto phase = std::make_shared<MediumPhase>();
            if (type == "hg") {
                fields(value, {"type", "g"}, phase_where);
                if (value.contains("g")) phase->g1 = volume_field(value.at("g"), phase_where + "/g");
            } else if (type == "dual_hg") {
                fields(value, {"type", "g1", "g2", "weight"}, phase_where);
                phase->kind = PhaseKind::DualHg;
                phase->g1 = volume_field(required(value, "g1", phase_where), phase_where + "/g1");
                phase->g2 = volume_field(required(value, "g2", phase_where), phase_where + "/g2");
                phase->weight = volume_field(required(value, "weight", phase_where), phase_where + "/weight");
            } else if (type == "rayleigh") {
                fields(value, {"type"}, phase_where);
                phase->kind = PhaseKind::Rayleigh;
            } else
                fail(phase_where + "/type", "must be hg, dual_hg or rayleigh");
            guarded([&] { validate_phase_descriptor(*phase); }, phase_where);
            material->phase = std::move(phase);
        }
        insert(volume_material_names, material->name, scene.volume_materials.size(), where);
        scene.volume_materials.push_back(std::move(material));
    }
}

void SceneParser::parse_media() {
    const auto &camera = document.at("camera");
    const auto camera_where = root + "/camera";
    for (const auto &medium : list(document, "media", root)) {
        const auto where = root + "/media";
        Medium value;
        Mat4 boundary_transform = runes::identity_matrix<4>();
        value.name = word(medium, "id", where);
        const auto type = word(medium, "type", where);
        if (type == "vacuum")
            fields(medium, {"id", "type", "ior"}, where);
        else {
            const bool material_defined = medium.contains("material");
            if (type != "homogeneous" && type != "grid") fail(where, "medium type must be vacuum, homogeneous or grid");
            if (type == "homogeneous" && !material_defined)
                fields(medium, {"id", "type", "sigma_a", "sigma_s", "g", "ior", "emission"}, where);
            else if (type == "homogeneous")
                fields(medium,
                       {"id",
                        "type",
                        "material",
                        "sigma_a",
                        "sigma_s",
                        "g",
                        "ior",
                        "emission",
                        "filename",
                        "emission_grid",
                        "temperature_grid",
                        "temperature_scale",
                        "temperature_offset",
                        "emission_scale",
                        "matrix",
                        "translate",
                        "scale",
                        "rotate_x",
                        "rotate_y",
                        "rotate_z"},
                       where);
            else
                fields(medium,
                       {"id",
                        "type",
                        "sigma_a",
                        "sigma_s",
                        "g",
                        "material",
                        "ior",
                        "filename",
                        "grid",
                        "density_scale",
                        "matrix",
                        "translate",
                        "scale",
                        "rotate_x",
                        "rotate_y",
                        "rotate_z",
                        "emission",
                        "emission_grid",
                        "temperature_grid",
                        "temperature_scale",
                        "temperature_offset",
                        "emission_scale"},
                       where);
            value.kind = type == "grid" ? MediumKind::Grid : MediumKind::Homogeneous;
            if (material_defined) {
                for (const auto key : {"sigma_a", "sigma_s", "g"})
                    if (medium.contains(key))
                        fail(where + "/" + key, "cannot combine material and legacy coefficients");
                value.material = scene.volume_materials[reference(
                    volume_material_names, word(medium, "material", where), where + "/material")];
                // Storage placeholders only: transport consumes the material.
                value.sigma_a = value.material->extinction;
                if (value.material->anisotropy->constant()) value.g = value.material->anisotropy->constant_value()[0];
            }
            auto read_coefficient = [&](const Json &input, const char *role, Vec3 &rgb,
                                        std::optional<SpectralCurve> &spectrum) {
                const auto role_where = where + "/" + role;
                if (input.is_object()) spectrum = spectral_curve(input, role_where);
                else rgb = color(input, role_where, false);
            };
            if (!material_defined) {
                read_coefficient(required(medium, "sigma_a", where), "sigma_a", value.sigma_a, value.sigma_a_spectrum);
                read_coefficient(required(medium, "sigma_s", where), "sigma_s", value.sigma_s, value.sigma_s_spectrum);
                value.g = scalar(medium, "g", 0.f, where);
                if (!valid_phase_asymmetry(value.g)) fail(where + "/g", "must be strictly between -1 and 1");
            }
            if (medium.contains("emission"))
                read_coefficient(medium.at("emission"), "emission", value.emission, value.emission_spectrum);
            if (!finite_extinction(value)) fail(where, "extinction exceeds FP32 range");
            if (medium_has_spectra(value)) guarded([&] { validate_medium_spectra(value); }, where);
            if (type == "grid" || medium.contains("emission_grid") || medium.contains("temperature_grid")) {
                const auto path = asset_path(source, required(medium, "filename", where), where + "/filename");
                (void)nano_vdb_grid(path, where);
                if (type == "grid") {
                    value.density_scale = scalar(medium, "density_scale", 1.f, where);
                    if (value.density_scale < 0.f) fail(where, "density_scale must be nonnegative");
                }
                auto load_field = [&](const std::string &field) { return density_asset(path, field, where); };
                if (type == "grid")
                    value.grid = load_field(medium.contains("grid") ? word(medium, "grid", where) : "density");
                if (medium.contains("emission_grid")) {
                    if (!medium.contains("emission")) fail(where, "emission_grid requires an emission coefficient");
                    value.emission_grid = load_field(word(medium, "emission_grid", where));
                }
                if (medium.contains("temperature_grid")) {
                    value.temperature_grid = load_field(word(medium, "temperature_grid", where));
                    value.temperature_scale = scalar(medium, "temperature_scale", 1.f, where);
                    value.temperature_offset = scalar(medium, "temperature_offset", 0.f, where);
                    value.emission_scale = scalar(medium, "emission_scale", 1.f, where);
                    if (value.temperature_scale < 0.f || value.emission_scale < 0.f)
                        fail(where, "temperature and emission scales must be nonnegative");
                    guarded(
                        [&] {
                            validate_temperature_range(value.temperature_grid->range_max, value.temperature_offset,
                                                       value.temperature_scale);
                        },
                        where);
                }
            } else if (medium.contains("filename"))
                fail(where + "/filename", "homogeneous medium filename requires emission_grid or temperature_grid");
            if (!medium.contains("temperature_grid") &&
                (medium.contains("temperature_scale") || medium.contains("temperature_offset") ||
                 medium.contains("emission_scale")))
                fail(where, "temperature controls require temperature_grid");
            if (type == "grid" || material_defined)
                boundary_transform = unit_scaled_transform(medium, scene.source_meters_per_unit, where).forward;
        }
        value.ior = scalar(medium, "ior", 1.f, where);
        if (value.ior <= 0.f) fail(where, "medium IOR must be positive");
        insert(medium_names, value.name, scene.media.size(), where);
        scene.boundary_regions.push_back({.name = value.name, .medium_index = std::uint32_t(scene.media.size()),
                                          .object_to_world = boundary_transform, .boundary_medium = true});
        scene.media.push_back(std::move(value));
    }
    if (camera.contains("medium")) {
        const auto id = medium_reference(camera.at("medium"), camera_where + "/medium");
        if (id != ~0u) scene.camera.medium_index = id;
    }
    if (document.contains("environment_medium")) {
        const auto index =
            reference(medium_names, word(document, "environment_medium", root), root + "/environment_medium");
        if (scene.media[index].kind != MediumKind::Vacuum)
            fail(root + "/environment_medium", "unbounded media are unsupported; use volumes");
    }
}

void SceneParser::parse_volumes() {
    Names volume_names;
    for (const auto &region : list(document, "volumes", root)) {
        const auto where = root + "/volumes";
        fields(region,
               {"id", "medium", "min", "max", "matrix", "translate", "scale", "rotate_x", "rotate_y", "rotate_z"},
               where);
        Volume value;
        value.name = word(region, "id", where);
        value.medium_index = reference(medium_names, word(region, "medium", where), where + "/medium");
        const auto &medium = scene.media[value.medium_index];
        if (medium.kind != MediumKind::Grid) {
            value.bounds = {vec3(required(region, "min", where), where + "/min"),
                            vec3(required(region, "max", where), where + "/max")};
            if (!(value.bounds.max[0] > value.bounds.min[0] && value.bounds.max[1] > value.bounds.min[1] &&
                  value.bounds.max[2] > value.bounds.min[2]))
                fail(where, "volume bounds must have positive extent");
        } else if (region.contains("min") || region.contains("max"))
            fail(where, "grid bounds are derived from density support");
        value.object_to_world = unit_scaled_transform(region, scene.source_meters_per_unit, where).forward;
        insert(volume_names, value.name, scene.volumes.size(), where);
        scene.volumes.push_back(std::move(value));
    }
}

} // namespace sowilo::scene_io
