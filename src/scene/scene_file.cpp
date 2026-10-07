#include "scene/scene.hpp"
#include "geometry/obj_loader.hpp"
#include "geometry/ply_loader.hpp"
#include "geometry/bounds.hpp"
#include "texture/image_loader.hpp"
#include "texture/ranges.hpp"
#include "volume/vdb/loaders.hpp"
#include "volume/density_grid.hpp"
#include "volume/blackbody.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace sowilo {
namespace {
using Json = nlohmann::json;

[[noreturn]] void fail(const std::string &where, const std::string &message) {
    throw SceneError(where + ": " + message);
}
template <typename Error = std::invalid_argument, typename Work>
decltype(auto) guarded(Work work, const std::string &where) {
    try {
        return work();
    } catch (const Error &error) {
        fail(where, error.what());
    }
}

std::string location(const std::filesystem::path &path) {
    const auto utf8 = path.generic_u8string();
    return {utf8.begin(), utf8.end()};
}
// Build the DOM from the public SAX interface. The callback DOM parser scans
// the parent for discarded values after every object, making instance arrays
// quadratic even when the callback never discards anything.
class SceneJsonParser final : public nlohmann::json_sax<Json> {
    struct Frame {
        Json *container;
        Json *member{};
    };
    Json &document_;
    const std::string &where_;
    std::vector<Frame> stack_;

    Json &append(Json value) {
        if (stack_.empty()) return document_ = std::move(value);
        auto &frame = stack_.back();
        if (frame.container->is_array()) {
            frame.container->push_back(std::move(value));
            return frame.container->back();
        }
        return *frame.member = std::move(value);
    }

  public:
    SceneJsonParser(Json &document, const std::string &where) : document_{document}, where_{where} {}
    bool null() override {
        append(nullptr);
        return true;
    }
    bool boolean(bool value) override {
        append(value);
        return true;
    }
    bool number_integer(number_integer_t value) override {
        append(value);
        return true;
    }
    bool number_unsigned(number_unsigned_t value) override {
        append(value);
        return true;
    }
    bool number_float(number_float_t value, const string_t &) override {
        append(value);
        return true;
    }
    bool string(string_t &value) override {
        append(std::move(value));
        return true;
    }
    bool binary(binary_t &value) override {
        append(Json::binary(std::move(value)));
        return true;
    }
    bool start_object(std::size_t) override {
        stack_.push_back({&append(Json::object())});
        return true;
    }
    bool key(string_t &value) override {
        auto &frame = stack_.back();
        auto &object = frame.container->get_ref<Json::object_t &>();
        const auto [member, inserted] = object.try_emplace(std::move(value), nullptr);
        if (!inserted) fail(where_, "duplicate JSON key '" + member->first + "'");
        frame.member = &member->second;
        return true;
    }
    bool end_object() override {
        stack_.pop_back();
        return true;
    }
    bool start_array(std::size_t) override {
        stack_.push_back({&append(Json::array())});
        return true;
    }
    bool end_array() override {
        stack_.pop_back();
        return true;
    }
    bool parse_error(std::size_t, const std::string &, const Json::exception &error) override {
        fail(where_, error.what());
    }
};
void fields(const Json &value, std::initializer_list<std::string_view> allowed, const std::string &where) {
    if (!value.is_object()) fail(where, "expected object");
    for (auto it = value.begin(); it != value.end(); ++it)
        if (std::find(allowed.begin(), allowed.end(), it.key()) == allowed.end())
            fail(where + "/" + it.key(), "unsupported property");
}
const Json &required(const Json &value, std::string_view key, const std::string &where) {
    auto it = value.find(std::string(key));
    if (it == value.end()) fail(where + "/" + std::string(key), "required property is missing");
    return *it;
}
float number(const Json &value, const std::string &where) {
    if (!value.is_number()) fail(where, "expected finite number");
    const double result = value.get<double>();
    if (!std::isfinite(result) || std::abs(result) > std::numeric_limits<float>::max())
        fail(where, "number is outside the finite float range");
    return static_cast<float>(result);
}
float scalar(const Json &value, std::string_view key, float fallback, const std::string &where) {
    return value.contains(key) ? number(value.at(key), where + "/" + std::string(key)) : fallback;
}
std::string text(const Json &value, const std::string &where) {
    if (!value.is_string() || value.get_ref<const std::string &>().empty()) fail(where, "expected nonempty string");
    return value.get<std::string>();
}
std::string word(const Json &value, std::string_view key, const std::string &where) {
    return text(required(value, key, where), where + "/" + std::string(key));
}
bool flag(const Json &value, std::string_view key, bool fallback, const std::string &where) {
    if (!value.contains(key)) return fallback;
    if (!value.at(key).is_boolean()) fail(where + "/" + std::string(key), "expected boolean");
    return value.at(key).get<bool>();
}
template <std::size_t N> std::array<float, N> array(const Json &value, const std::string &where) {
    if (!value.is_array() || value.size() != N) fail(where, "expected array of " + std::to_string(N) + " numbers");
    std::array<float, N> result;
    for (std::size_t i = 0; i < N; ++i) result[i] = number(value[i], where + "/" + std::to_string(i));
    return result;
}
Vec3 vec3(const Json &value, const std::string &where) {
    const auto a = array<3>(value, where);
    return {a[0], a[1], a[2]};
}
Vec2 vec2(const Json &value, const std::string &where) {
    const auto a = array<2>(value, where);
    return {a[0], a[1]};
}
Vec3 color(const Json &value, const std::string &where, bool reflectance) {
    const Vec3 v = vec3(value, where);
    if (v.x < 0 || v.y < 0 || v.z < 0 || (reflectance && (v.x > 1 || v.y > 1 || v.z > 1)))
        fail(where, reflectance ? "reflectance must be in [0,1]" : "components must be nonnegative");
    return v;
}
const Json &list(const Json &value, std::string_view key, const std::string &where) {
    static const Json empty = Json::array();
    if (!value.contains(key)) return empty;
    const Json &result = value.at(key);
    if (!result.is_array()) fail(where + "/" + std::string(key), "expected array");
    return result;
}
std::uint32_t index(std::size_t size, const std::string &where) {
    if (size >= std::numeric_limits<std::uint32_t>::max()) fail(where, "too many records for uint32 indices");
    return static_cast<std::uint32_t>(size);
}
using Names = std::unordered_map<std::string, std::uint32_t>;
void insert(Names &names, const std::string &name, std::size_t size, const std::string &where) {
    if (!names.emplace(name, index(size, where)).second) fail(where, "duplicate id '" + name + "'");
}
std::uint32_t reference(const Names &names, const std::string &name, const std::string &where) {
    const auto found = names.find(name);
    if (found == names.end()) fail(where, "unknown reference '" + name + "'");
    return found->second;
}
std::filesystem::path asset_path(const std::filesystem::path &scene, const Json &value, const std::string &where) {
    const auto name = text(value, where);
    std::filesystem::path path{std::u8string{name.begin(), name.end()}};
    if (path.is_relative()) path = scene.parent_path() / path;
    path = std::filesystem::absolute(path).lexically_normal();
    if (!std::filesystem::is_regular_file(path)) fail(where, "asset file does not exist: " + location(path));
    return path;
}

Mat4 scale_matrix(Vec3 v) {
    Mat4 m;
    m(0, 0) = v.x;
    m(1, 1) = v.y;
    m(2, 2) = v.z;
    return m;
}
Mat4 rotation(unsigned axis, float degrees) {
    const float radians = degrees * (std::numbers::pi_v<float> / 180.f);
    const float c = std::cos(radians), s = std::sin(radians);
    const unsigned a = (axis + 1) % 3, b = (axis + 2) % 3;
    Mat4 result;
    result(a, a) = c;
    result(a, b) = -s;
    result(b, a) = s;
    result(b, b) = c;
    return result;
}
Mat4 transform(const Json &value, const std::string &where) {
    Mat4 result;
    if (value.contains("matrix")) {
        for (const auto key : {"translate", "scale", "rotate_x", "rotate_y", "rotate_z"})
            if (value.contains(key)) fail(where, "matrix and TRS cannot be combined");
        result.values = array<16>(value.at("matrix"), where + "/matrix");
    } else {
        if (value.contains("translate")) {
            const auto v = vec3(value.at("translate"), where + "/translate");
            result(0, 3) = v.x;
            result(1, 3) = v.y;
            result(2, 3) = v.z;
        }
        result = result * rotation(2, scalar(value, "rotate_z", 0.f, where)) *
                 rotation(1, scalar(value, "rotate_y", 0.f, where)) *
                 rotation(0, scalar(value, "rotate_x", 0.f, where));
        if (value.contains("scale")) result = result * scale_matrix(vec3(value.at("scale"), where + "/scale"));
    }
    return result;
}
struct ScaledTransform {
    Mat4 forward, inverse;
};
ScaledTransform unit_scaled_transform(const Json &value, float unit, const std::string &where) {
    const auto forward = scale_matrix({unit, unit, unit}) * transform(value, where);
    const auto inverse = guarded<std::exception>([&] { return inverse_affine(forward); }, where);
    return {forward, inverse};
}
struct SceneSections {
    const Json &document;
    const std::filesystem::path &source;
    const std::string &root;
    HostScene &scene;
    StartupMetrics *metrics;
    Names medium_names, checker_names, image_names, texture_names;
    Names material_names, emitter_names, mesh_names, instance_names;
    Names volume_field_names, volume_material_names;
    std::vector<std::uint8_t> volume_field_states;
    unsigned volume_field_depth{};
    std::map<std::pair<std::filesystem::path, std::string>, std::shared_ptr<const FieldAsset>> field_assets;
    std::map<std::pair<std::filesystem::path, std::string>, std::shared_ptr<const DensityGrid>> density_grids;
    std::vector<std::uint32_t> texture_order;
    std::vector<TextureRange> texture_bounds;

    std::uint32_t medium_reference(const Json &value, const std::string &where) {
        return value.is_null() ? ~0u : reference(medium_names, text(value, where), where);
    }
    void validate_root(std::uint32_t i, const std::string &where, bool bounded = true) {
        const auto b = texture_bounds[i].upper;
        if (bounded && (b.x > 1.f || b.y > 1.f || b.z > 1.f)) fail(where, "texture root must stay in [0,1]");
        guarded([&] { (void)texture_program(scene.textures, texture_order, i); }, where);
    }
    FloatTextureRef float_texture(const Json &value, const std::string &key, const std::string &where,
                                  bool bounded = true) {
        const auto node = reference(texture_names, word(value, key, where), where + "/" + key);
        if (scene.textures[node].value_type != TextureValue::Float) fail(where, key + " requires a float texture");
        validate_root(node, where, bounded);
        return FloatTextureRef{node};
    }
    ColorTextureRef color_texture(const Json &value, const std::string &key, const std::string &where) {
        const auto node = reference(texture_names, word(value, key, where), where + "/" + key);
        if (scene.textures[node].value_type != TextureValue::Color) fail(where, key + " requires a color texture");
        validate_root(node, where);
        return ColorTextureRef{node};
    }

    VolumeFieldRef volume_field(const Json &value, const std::string &where) {
        if (value.is_string()) return volume_field_definition(reference(volume_field_names, text(value, where), where));
        if (value.is_number()) return field_constant(number(value, where));
        if (value.is_array()) return field_constant(vec3(value, where));
        fail(where, "expected volume field reference, scalar or RGB constant");
    }

    std::shared_ptr<const DensityGrid> density_asset(const std::filesystem::path &path, const std::string &name,
                                                     const std::string &where) {
        if (path.extension() != ".vdb" && path.extension() != ".nvdb")
            fail(where, "grid input must be a .vdb or .nvdb file");
        auto &asset = density_grids[{path, name}];
        guarded<std::exception>(
            [&] {
                if (!asset)
                    asset = path.extension() == ".nvdb" ? load_nvdb_density(path, name) : load_vdb_density(path, name);
            },
            where);
        field_assets[{path, name}] = std::static_pointer_cast<const FieldAsset>(asset);
        return asset;
    }

    void preload_shared_density_fields() {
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

    VolumeFieldRef volume_field_definition(std::uint32_t index) {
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
            fields(
                definition,
                {"id", "type", "filename", "grid", "matrix", "translate", "scale", "rotate_x", "rotate_y", "rotate_z"},
                where);
            const auto path = asset_path(source, required(definition, "filename", where), where + "/filename");
            const bool nano = path.extension() == ".nvdb";
            if (!nano && path.extension() != ".vdb") fail(where, "grid input must be a .vdb or .nvdb file");
            const auto name = definition.contains("grid") ? word(definition, "grid", where) : "density";
            auto &asset = field_assets[{path, name}];
            guarded<std::exception>(
                [&] {
                    if (!asset) asset = nano ? load_nvdb_field(path, name) : load_vdb_field(path, name);
                    // The field transform is in region-local source units. The
                    // region, including meters_per_unit, supplies world placement.
                    result = field_grid({asset, transform(definition, where)});
                },
                where);
        } else if (type == "remap") {
            fields(definition, {"id", "type", "input", "scale", "offset"}, where);
            const auto input = volume_field(required(definition, "input", where), where + "/input");
            guarded<std::exception>(
                [&] {
                    result = field_remap(input, scalar(definition, "scale", 1.f, where),
                                         scalar(definition, "offset", 0.f, where));
                },
                where);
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
                guarded<std::exception>([&] { result = field_scalar_ramp(input, std::move(ramp)); }, where);
            } else {
                std::vector<ColorRampPoint> ramp;
                for (std::size_t i = 0; i != points.size(); ++i) {
                    const auto at = where + "/points/" + std::to_string(i);
                    fields(points[i], {"position", "value"}, at);
                    ramp.push_back({number(required(points[i], "position", at), at + "/position"),
                                    vec3(required(points[i], "value", at), at + "/value")});
                }
                guarded<std::exception>([&] { result = field_color_ramp(input, std::move(ramp)); }, where);
            }
        } else if (type == "rgb") {
            fields(definition, {"id", "type", "r", "g", "b"}, where);
            const auto r = volume_field(required(definition, "r", where), where + "/r");
            const auto g = volume_field(required(definition, "g", where), where + "/g");
            const auto b = volume_field(required(definition, "b", where), where + "/b");
            guarded<std::exception>([&] { result = field_rgb(r, g, b); }, where);
        } else
            fail(where + "/type", "unsupported volume field type '" + type + "'");
        volume_field_states[index] = 2;
        --volume_field_depth;
        return scene.volume_fields[index] = std::move(result);
    }

    void parse_volume_materials() {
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
            const auto extinction = volume_field(required(definition, "extinction", where), where + "/extinction");
            if (extinction->type != VolumeFieldType::Color) fail(where + "/extinction", "requires an RGB volume field");
            if (extinction->lower.x < 0.f || extinction->lower.y < 0.f || extinction->lower.z < 0.f)
                fail(where + "/extinction", "extinction must stay nonnegative");
            material->extinction = extinction->constant() ? extinction->constant_value() : extinction->upper;
            if (!extinction->constant()) material->extinction_field = extinction;
            if (definition.contains("albedo"))
                material->albedo = volume_field(definition.at("albedo"), where + "/albedo");
            if (material->albedo->type != VolumeFieldType::Color)
                fail(where + "/albedo", "requires an RGB volume field");
            const auto a = material->albedo;
            if (a->lower.x < 0.f || a->lower.y < 0.f || a->lower.z < 0.f || a->upper.x > 1.f || a->upper.y > 1.f ||
                a->upper.z > 1.f)
                fail(where + "/albedo", "volume albedo must stay in [0,1]");
            if (definition.contains("anisotropy"))
                material->anisotropy = volume_field(definition.at("anisotropy"), where + "/anisotropy");
            if (material->anisotropy->type != VolumeFieldType::Scalar)
                fail(where + "/anisotropy", "requires a scalar volume field");
            if (!valid_phase_asymmetry(material->anisotropy->lower.x) ||
                !valid_phase_asymmetry(material->anisotropy->upper.x))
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

    void parse_media() {
        const auto &camera = document.at("camera");
        const auto camera_where = root + "/camera";
        for (const auto &medium : list(document, "media", root)) {
            const auto where = root + "/media";
            Medium value;
            value.name = word(medium, "id", where);
            const auto type = word(medium, "type", where);
            if (type == "vacuum")
                fields(medium, {"id", "type", "ior"}, where);
            else {
                const bool material_defined = medium.contains("material");
                if (type != "homogeneous" && type != "grid")
                    fail(where, "medium type must be vacuum, homogeneous or grid");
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
                    if (value.material->anisotropy->constant())
                        value.g = value.material->anisotropy->constant_value().x;
                } else {
                    value.sigma_a = color(required(medium, "sigma_a", where), where + "/sigma_a", false);
                    value.sigma_s = color(required(medium, "sigma_s", where), where + "/sigma_s", false);
                    value.g = scalar(medium, "g", 0.f, where);
                    if (!valid_phase_asymmetry(value.g)) fail(where + "/g", "must be strictly between -1 and 1");
                }
                if (medium.contains("emission"))
                    value.emission = color(medium.at("emission"), where + "/emission", false);
                if (!finite_extinction(value)) fail(where, "extinction exceeds FP32 range");
                if (type == "grid" || medium.contains("emission_grid") || medium.contains("temperature_grid")) {
                    const auto path = asset_path(source, required(medium, "filename", where), where + "/filename");
                    const bool nano = path.extension() == ".nvdb";
                    if (!nano && path.extension() != ".vdb") fail(where, "grid input must be a .vdb or .nvdb file");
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
                                validate_temperature_range(value.temperature_grid->maximum(), value.temperature_offset,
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
                    value.object_to_world = unit_scaled_transform(medium, scene.source_meters_per_unit, where).forward;
            }
            value.ior = scalar(medium, "ior", 1.f, where);
            if (value.ior <= 0.f) fail(where, "medium IOR must be positive");
            insert(medium_names, value.name, scene.media.size(), where);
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

    void parse_volumes() {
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
                if (!(value.bounds.max.x > value.bounds.min.x && value.bounds.max.y > value.bounds.min.y &&
                      value.bounds.max.z > value.bounds.min.z))
                    fail(where, "volume bounds must have positive extent");
            } else if (region.contains("min") || region.contains("max"))
                fail(where, "grid bounds are derived from density support");
            value.object_to_world = unit_scaled_transform(region, scene.source_meters_per_unit, where).forward;
            insert(volume_names, value.name, scene.volumes.size(), where);
            scene.volumes.push_back(std::move(value));
        }
    }

    void parse_lights() {
        Names light_names;
        for (const auto &light : list(document, "lights", root)) {
            const auto where = root + "/lights/" + word(light, "id", root + "/lights");
            const auto type = word(light, "type", where);
            AnalyticLight value;
            value.name = word(light, "id", where);
            if (type == "point")
                fields(light, {"id", "type", "position", "intensity"}, where);
            else if (type == "spot") {
                fields(light, {"id", "type", "position", "direction", "intensity", "inner_angle", "outer_angle"},
                       where);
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

    void parse_textures() {
        const auto &texture_list = list(document, "textures", root);
        Names image_resources;
        for (const auto &texture : texture_list)
            insert(texture_names, word(texture, "id", root + "/textures"), texture_names.size(), root + "/textures");
        for (const auto &texture : texture_list) {
            const auto where = root + "/textures/" + word(texture, "id", root + "/textures");
            TextureNode node;
            node.name = word(texture, "id", where);
            const auto value_type = texture.contains("value_type") ? word(texture, "value_type", where) : "color";
            if (value_type != "float" && value_type != "color") fail(where, "value_type must be float or color");
            node.value_type = value_type == "float" ? TextureValue::Float : TextureValue::Color;
            auto texture_value = [&](const Json &value, const std::string &at) {
                if (node.value_type == TextureValue::Color) return color(value, at, false);
                const auto v = number(value, at);
                if (v < 0.f) fail(at, "texture constant must be nonnegative");
                return Vec3{v, v, v};
            };
            const auto type = word(texture, "type", where);
            if (type == "constant") {
                fields(texture, {"id", "type", "value_type", "value"}, where);
                node.value = texture_value(required(texture, "value", where), where + "/value");
            } else if (type == "scale") {
                fields(texture, {"id", "type", "value_type", "a", "b"}, where);
                node.operation = TextureOperation::Scale;
                node.first = reference(texture_names, word(texture, "a", where), where + "/a");
                node.second = reference(texture_names, word(texture, "b", where), where + "/b");
            } else if (type == "sqrt") {
                fields(texture, {"id", "type", "value_type", "input"}, where);
                node.operation = TextureOperation::Sqrt;
                node.first = reference(texture_names, word(texture, "input", where), where + "/input");
            } else if (type == "image") {
                fields(texture, {"id", "type", "value_type", "filename", "coordinates", "channel", "encoding"}, where);
                ImageTexture image;
                image.name = node.name;
                const auto filename = asset_path(source, required(texture, "filename", where), where);
                const auto encoding = texture.contains("encoding")
                                          ? word(texture, "encoding", where)
                                          : (node.value_type == TextureValue::Float ? "linear" : "srgb");
                if (encoding != "linear" && encoding != "srgb") fail(where, "encoding must be linear or srgb");
                auto extension = filename.extension().string();
                std::transform(extension.begin(), extension.end(), extension.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (texture.contains("encoding") && encoding == "srgb" && extension != ".png")
                    fail(where, "srgb encoding is only supported for PNG images");
                const auto resource_key = location(std::filesystem::weakly_canonical(filename)) +
                                          (extension == ".png" ? "|" + encoding : "|linear");
                if (image_resources.contains(resource_key))
                    image.shared_pixels = image_resources.at(resource_key);
                else {
                    auto decoded = load_texture_image(filename, encoding == "srgb", metrics);
                    decoded.name = std::move(image.name);
                    image = std::move(decoded);
                    image_resources.emplace(resource_key, index(scene.images.size(), where));
                }
                if (texture.contains("channel")) {
                    if (node.value_type != TextureValue::Float) fail(where, "channel is only valid for float images");
                    const auto channel = word(texture, "channel", where);
                    if (channel == "r")
                        node.channel = 0;
                    else if (channel == "g")
                        node.channel = 1;
                    else if (channel == "b")
                        node.channel = 2;
                    else if (channel == "luminance")
                        node.channel = 3;
                    else if (channel == "alpha")
                        node.channel = 4;
                    else if (channel == "average")
                        node.channel = 5;
                    else
                        fail(where, "channel must be r, g, b, luminance, alpha or average");
                }
                const auto &coordinates = required(texture, "coordinates", where);
                fields(coordinates, {"type", "scale", "offset"}, where + "/coordinates");
                if (word(coordinates, "type", where) != "uv_mapping") fail(where, "only UV mapping is supported");
                if (coordinates.contains("scale")) image.uv_scale = vec2(coordinates.at("scale"), where);
                if (coordinates.contains("offset")) image.uv_offset = vec2(coordinates.at("offset"), where);
                node.operation = TextureOperation::Image;
                node.first = index(scene.images.size(), where);
                insert(image_names, image.name, scene.images.size(), where);
                scene.images.push_back(std::move(image));
            } else {
                fields(texture, {"id", "type", "value_type", "dimensions", "even", "odd", "coordinates"}, where);
                if (type != "checker" || scalar(texture, "dimensions", 2.f, where) != 2.f)
                    fail(where, "only 2D checker texture is supported");
                Checker checker;
                checker.name = node.name;
                auto constant = [&](std::string_view key) {
                    const auto &child = required(texture, key, where);
                    const auto at = where + "/" + std::string(key);
                    fields(child, {"type", "value_type", "value"}, at);
                    if (word(child, "type", at) != "constant" || word(child, "value_type", at) != value_type)
                        fail(at, "expected constant " + value_type);
                    const auto result = texture_value(required(child, "value", at), at + "/value");
                    if (result.x > 1.f || result.y > 1.f || result.z > 1.f) fail(at, "reflectance must be in [0,1]");
                    return result;
                };
                checker.even = constant("even");
                checker.odd = constant("odd");
                const auto &coordinates = required(texture, "coordinates", where);
                fields(coordinates, {"type", "scale", "offset"}, where + "/coordinates");
                if (word(coordinates, "type", where) != "uv_mapping")
                    fail(where + "/coordinates", "only UV mapping is supported");
                if (coordinates.contains("scale"))
                    checker.uv_scale = vec2(coordinates.at("scale"), where + "/coordinates/scale");
                if (coordinates.contains("offset"))
                    checker.uv_offset = vec2(coordinates.at("offset"), where + "/coordinates/offset");
                node.operation = TextureOperation::Checker;
                node.first = index(scene.checkers.size(), where);
                insert(checker_names, checker.name, scene.checkers.size(), where);
                scene.checkers.push_back(checker);
            }
            scene.textures.push_back(node);
        }
        try {
            texture_order = texture_topology(scene.textures, scene.images.size(), scene.checkers.size());
            const auto statistics = prepare_image_statistics(scene.images, metrics);
            StartupTimer ranges{metrics, "texture_graph_ranges"};
            texture_bounds = texture_ranges(scene.textures, texture_order, scene.images, scene.checkers, statistics);
        } catch (const std::invalid_argument &error) {
            fail(root + "/textures", error.what());
        }
    }

    void parse_materials() {
        for (const auto &surface : list(document, "surfaces", root)) {
            const auto where = root + "/surfaces";
            const auto type = word(surface, "type", where);
            if (type == "matte")
                fields(surface,
                       {"id", "type", "color", "color_texture", "alpha_texture", "normal_texture", "bump_texture"},
                       where);
            else if (type == "diffusetransmission")
                fields(surface,
                       {"id", "type", "color", "color_texture", "transmittance", "transmittance_texture", "scale",
                        "alpha_texture", "normal_texture", "bump_texture"},
                       where);
            else if (type == "coateddiffuse")
                fields(surface,
                       {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "ior",
                        "remap_roughness", "thickness", "albedo", "g", "alpha_texture", "normal_texture",
                        "bump_texture"},
                       where);
            else if (type == "coatedconductor")
                fields(surface,
                       {"id", "type", "eta", "k", "reflectance", "reflectance_texture", "roughness",
                        "roughness_texture", "substrate_roughness", "ior", "remap_roughness", "thickness", "albedo",
                        "g", "alpha_texture", "normal_texture", "bump_texture"},
                       where);
            else if (type == "plastic")
                fields(surface,
                       {"id", "type", "color", "color_texture", "roughness", "roughness_texture", "u_roughness",
                        "v_roughness", "u_roughness_texture", "v_roughness_texture", "ior", "remap_roughness",
                        "absorption", "thickness", "alpha_texture", "normal_texture", "bump_texture"},
                       where);
            else if (type == "conductor")
                fields(surface,
                       {"id", "type", "eta", "k", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                        "u_roughness_texture", "v_roughness_texture", "remap_roughness", "alpha_texture",
                        "normal_texture", "bump_texture"},
                       where);
            else if (type == "dielectric")
                fields(surface,
                       {"id", "type", "ior", "roughness", "roughness_texture", "u_roughness", "v_roughness",
                        "u_roughness_texture", "v_roughness_texture", "remap_roughness", "alpha_texture",
                        "normal_texture", "bump_texture"},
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
            if (surface.contains("alpha_texture"))
                material.alpha_texture = float_texture(surface, "alpha_texture", where);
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
            if (surface.contains("amount_texture"))
                material.mix_texture = float_texture(surface, "amount_texture", where);
            if (material.roughness < 0.f || material.roughness > 1.f) fail(where, "invalid roughness");
            if (material.ior <= 0.f) fail(where, "invalid index of refraction");
            if (material.thickness < 0.f) fail(where, "invalid thickness");
            if (type == "coatedconductor") {
                material.substrate_roughness = scalar(surface, "substrate_roughness", 0.f, where);
                if (material.substrate_roughness <= 0.f || material.substrate_roughness > 1.f)
                    fail(where, "coated conductor requires a rough substrate in (0,1]");
                material.conductor_reflectance =
                    surface.contains("reflectance") || surface.contains("reflectance_texture");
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

    void parse_emitters() {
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

    void parse_geometry() {
        const auto &geometries = list(document, "geometry", root);
        const auto geometry_where = root + "/geometry";
        scene.meshes.resize(geometries.size());
        mesh_names.reserve(geometries.size());
        unsigned file_meshes = 0;
        for (std::size_t i = 0; i < geometries.size(); ++i) {
            insert(mesh_names, word(geometries[i], "id", geometry_where), i, geometry_where);
            const auto type = word(geometries[i], "type", geometry_where);
            file_meshes += type == "obj" || type == "ply";
        }
        const auto load_geometry = [&](std::size_t i) {
            const auto &geometry = geometries[i];
            const auto &where = geometry_where;
            const auto type = word(geometry, "type", where);
            Mesh mesh;
            if (type == "obj" || type == "ply") {
                if (type == "obj")
                    fields(geometry, {"id", "type", "filename", "normal", "uv"}, where);
                else
                    fields(geometry, {"id", "type", "filename", "normal", "degenerate", "uv"}, where);
                const auto normal = geometry.contains("normal") ? word(geometry, "normal", where) : "source";
                if (normal != "source" && normal != "source_weighted")
                    fail(where, "mesh normal must be source or source_weighted");
                const auto filename = asset_path(source, required(geometry, "filename", where), where + "/filename");
                if (type == "obj")
                    mesh = load_obj(filename, normal == "source_weighted");
                else {
                    const auto degenerate =
                        geometry.contains("degenerate") ? word(geometry, "degenerate", where) : "reject";
                    if (degenerate != "reject" && degenerate != "discard")
                        fail(where, "PLY degenerate must be reject or discard");
                    StartupTimer ply{metrics, "ply_load"};
                    mesh = load_ply(filename, {.preserve_normal_magnitude = normal == "source_weighted",
                                               .discard_degenerate = degenerate == "discard"});
                }
                const auto uv = geometry.contains("uv") ? word(geometry, "uv", where) : "zero";
                if (uv != "zero" && uv != "triangle") fail(where, "missing UV mode must be zero or triangle");
                mesh.triangle_uvs = uv == "triangle";
            } else if (type == "quad") {
                fields(geometry, {"id", "type", "p0", "p1", "p2", "p3"}, where);
                guarded<SceneError>(
                    [&] {
                        mesh = make_quad_mesh(vec3(required(geometry, "p0", where), where + "/p0"),
                                              vec3(required(geometry, "p1", where), where + "/p1"),
                                              vec3(required(geometry, "p2", where), where + "/p2"),
                                              vec3(required(geometry, "p3", where), where + "/p3"));
                    },
                    where);
            } else if (type == "box") {
                fields(geometry, {"id", "type", "min", "max"}, where);
                guarded<SceneError>(
                    [&] {
                        mesh = make_box_mesh(vec3(required(geometry, "min", where), where + "/min"),
                                             vec3(required(geometry, "max", where), where + "/max"));
                    },
                    where);
            } else
                fail(where, "unsupported geometry type '" + type + "'");
            mesh.name = word(geometry, "id", where);
            scene.meshes[i] = std::move(mesh);
        };
        if (file_meshes < 2) {
            for (std::size_t i = 0; i < geometries.size(); ++i) load_geometry(i);
        } else {
            // Fixed result slots preserve geometry IDs and error order. Each PLY
            // task uses at most a 1 MiB read buffer; mesh storage is final output.
            const auto count = std::min({4u, std::max(1u, std::thread::hardware_concurrency()), file_meshes});
            std::atomic_size_t next{};
            std::vector<std::exception_ptr> errors(geometries.size());
            const auto work = [&] {
                for (auto i = next.fetch_add(1); i < geometries.size(); i = next.fetch_add(1)) {
                    try {
                        load_geometry(i);
                    } catch (...) {
                        errors[i] = std::current_exception();
                    }
                }
            };
            {
                std::vector<std::jthread> workers;
                for (unsigned i = 1; i < count; ++i) workers.emplace_back(work);
                work();
            }
            for (const auto &error : errors)
                if (error) std::rethrow_exception(error);
        }
    }

    void parse_instances() {
        StartupTimer instances{metrics, "instance_conversion"};
        const auto &instance_records = list(document, "instances", root);
        const auto where = root + "/instances";
        scene.instances.reserve(instance_records.size());
        instance_names.reserve(instance_records.size());
        for (const auto &instance : instance_records) {
            fields(instance,
                   {"id", "geometry", "surface", "area_emitter", "alpha_texture", "matrix", "translate", "scale",
                    "rotate_x", "rotate_y", "rotate_z", "orientation", "reverse_orientation", "interior", "exterior",
                    "velocity"},
                   where);
            Instance value;
            value.name = word(instance, "id", where);
            if (instance.contains("velocity"))
                value.velocity = vec3(instance.at("velocity"), where + "/velocity") * scene.source_meters_per_unit;
            const auto orientation =
                instance.contains("orientation") ? word(instance, "orientation", where) : "winding";
            if (orientation != "winding" && orientation != "source")
                fail(where, "orientation must be winding or source");
            value.source_orientation = orientation == "source";
            value.reverse_orientation = flag(instance, "reverse_orientation", false, where);
            value.mesh_index = reference(mesh_names, word(instance, "geometry", where), where + "/geometry");
            value.material_index = reference(material_names, word(instance, "surface", where), where + "/surface");
            if (instance.contains("area_emitter"))
                value.emitter_index =
                    reference(emitter_names, word(instance, "area_emitter", where), where + "/area_emitter");
            if (instance.contains("alpha_texture"))
                value.alpha_texture = float_texture(instance, "alpha_texture", where);
            const auto &material = scene.materials[value.material_index];
            if (instance.contains("interior") || instance.contains("exterior")) {
                MediumInterface boundary{medium_reference(required(instance, "interior", where), where + "/interior"),
                                         medium_reference(required(instance, "exterior", where), where + "/exterior")};
                if (!is_zero(value.velocity)) fail(where, "moving medium boundaries are unsupported");
                if (material.kind == MaterialKind::Mix || material.kind == MaterialKind::ThinDielectric)
                    fail(where, "mix and thin dielectric cannot define medium boundaries");
                if (value.alpha_texture || material.alpha_texture)
                    fail(where, "medium boundary cannot have cutout coverage");
                auto ior = [&](std::uint32_t id) { return id == ~0u ? 1.f : scene.media[id].ior; };
                if (material.kind == MaterialKind::Interface && ior(boundary.interior) != ior(boundary.exterior))
                    fail(where, "interface surface requires matching medium IORs");
                value.medium_interface = boundary;
            }
            if (material.kind == MaterialKind::Interface) {
                if (!value.medium_interface) fail(where, "interface surface requires interior/exterior media");
                if (value.emitter_index) fail(where, "interface surface cannot be an area emitter");
            }
            const auto matrices = unit_scaled_transform(instance, scene.source_meters_per_unit, where);
            value.object_to_world = matrices.forward;
            value.world_to_object = matrices.inverse;
            if (!finite(value.velocity)) fail(where, "instance velocity must be finite");
            if (!is_zero(value.velocity)) {
                const auto bounds = mesh_bounds(scene.meshes[value.mesh_index]).transformed(value.object_to_world);
                for (float time : {scene.camera.shutter_open, scene.camera.shutter_close})
                    if (!finite(bounds.lower + value.velocity * time) || !finite(bounds.upper + value.velocity * time))
                        fail(where, "instance motion endpoints must be finite");
            }
            insert(instance_names, value.name, scene.instances.size(), where);
            scene.instances.push_back(value);
        }
        instances.finish();
        if (metrics) {
            metrics->count("scene_instances", scene.instances.size());
            metrics->count("scene_meshes", scene.meshes.size());
        }
        if (scene.instances.empty() && scene.volumes.empty())
            fail(root + "/instances", "scene must contain an instance or volume");
    }

    void parse_environment() {
        if (document.contains("environment")) {
            const auto &environment = document.at("environment");
            const auto where = root + "/environment";
            fields(environment, {"type", "filename", "scale", "rotation", "projection"}, where);
            if (word(environment, "type", where) != "image") fail(where, "only image environment is supported");
            Environment value;
            value.source_path = asset_path(source, required(environment, "filename", where), where + "/filename");
            value.image = load_radiance_image(value.source_path);
            const auto projection =
                environment.contains("projection") ? word(environment, "projection", where) : "latlong";
            if (projection != "latlong" && projection != "equal_area")
                fail(where, "projection must be latlong or equal_area");
            value.projection =
                projection == "equal_area" ? EnvironmentProjection::EqualArea : EnvironmentProjection::LatLong;
            if (environment.contains("scale")) value.scale = color(environment.at("scale"), where + "/scale", false);
            if (environment.contains("rotation"))
                value.rotation = array<9>(environment.at("rotation"), where + "/rotation");
            auto column = [&](unsigned c) {
                return Vec3{value.rotation[c], value.rotation[c + 3], value.rotation[c + 6]};
            };
            const Vec3 a = column(0), b = column(1), c = column(2);
            if (std::abs(dot(a, a) - 1.f) > 1e-4f || std::abs(dot(b, b) - 1.f) > 1e-4f ||
                std::abs(dot(c, c) - 1.f) > 1e-4f || std::abs(dot(a, b)) > 1e-4f || std::abs(dot(b, c)) > 1e-4f ||
                std::abs(dot(c, a)) > 1e-4f)
                fail(where + "/rotation", "environment basis must be orthonormal");
            scene.environment = std::move(value);
        }
    }
};
} // namespace

HostScene load_scene(const std::filesystem::path &path, StartupMetrics *metrics) {
    const auto source = std::filesystem::absolute(path).lexically_normal();
    const std::string root = location(source);
    StartupTimer read{metrics, "json_read"};
    std::ifstream input(source, std::ios::binary | std::ios::ate);
    if (!input) fail(root, "cannot open scene JSON");
    const auto size = input.tellg();
    if (size < 0 || static_cast<std::uint64_t>(size) > std::string{}.max_size()) fail(root, "invalid scene JSON size");
    std::string json_text(static_cast<std::size_t>(size), '\0');
    input.seekg(0, std::ios::beg);
    if (size && !input.read(json_text.data(), size)) fail(root, "cannot read scene JSON");
    if (metrics) metrics->count("json_bytes", json_text.size());
    read.finish();
    StartupTimer parse{metrics, "json_parse"};
    Json document;
    SceneJsonParser parser{document, root};
    try {
        (void)Json::sax_parse(json_text, &parser);
    } catch (const Json::exception &error) {
        fail(root, error.what());
    }
    parse.finish();
    std::string{}.swap(json_text);
    fields(document,
           {"format", "format_version", "meters_per_unit", "integrator", "environment_medium", "meta", "camera", "film",
            "textures", "surfaces", "volume_fields", "volume_materials", "media", "volumes", "geometry", "instances",
            "area_emitters", "lights", "environment"},
           root);
    if (word(document, "format", root) != "sowilo.scene") fail(root + "/format", "expected sowilo.scene");
    const auto &integrator = required(document, "integrator", root);
    fields(integrator, {"type"}, root + "/integrator");
    if (word(integrator, "type", root + "/integrator") != "path")
        fail(root + "/integrator", "only path integrator is supported");
    HostScene scene;
    scene.source_path = source;
    scene.source_meters_per_unit = scalar(document, "meters_per_unit", 1.f, root);
    if (!(scene.source_meters_per_unit > 0.f)) fail(root + "/meters_per_unit", "must be positive");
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

    SceneSections sections{document, source, root, scene, metrics};
    sections.parse_volume_materials();
    sections.parse_media();
    sections.parse_volumes();
    sections.parse_lights();
    sections.parse_textures();
    sections.parse_materials();
    sections.parse_emitters();
    sections.parse_geometry();
    sections.parse_instances();
    sections.parse_environment();
    return scene;
}

} // namespace sowilo
