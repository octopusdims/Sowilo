#include "scene/io/json.hpp"
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>
#include <utility>

namespace sowilo::scene_io {
[[noreturn]] void fail(const std::string &where, const std::string &message) {
    throw SceneError(where + ": " + message);
}
bool nano_vdb_grid(const std::filesystem::path &path, const std::string &where) {
    const bool nano = path.extension() == ".nvdb";
    if (!nano && path.extension() != ".vdb") fail(where, "grid input must be a .vdb or .nvdb file");
    return nano;
}
namespace {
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
} // namespace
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
    if (v[0] < 0 || v[1] < 0 || v[2] < 0 || (reflectance && (v[0] > 1 || v[1] > 1 || v[2] > 1)))
        fail(where, reflectance ? "reflectance must be in [0,1]" : "components must be nonnegative");
    return v;
}
SpectralCurve spectral_curve(const Json &value, const std::string &where) {
    fields(value, {"samples"}, where);
    const auto &samples = required(value, "samples", where);
    const auto path = where + "/samples";
    if (!samples.is_array()) fail(path, "expected wavelength/value pairs");
    SpectralCurve curve;
    curve.knots.reserve(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i)
        curve.knots.push_back(vec2(samples[i], path + "/" + std::to_string(i)));
    guarded([&] { validate_spectral_curve(curve); }, path);
    return curve;
}
const Json &list(const Json &value, std::string_view key, const std::string &where) {
    static const Json empty = Json::array();
    if (!value.contains(key)) return empty;
    const Json &result = value.at(key);
    if (!result.is_array()) fail(where + "/" + std::string(key), "expected array");
    return result;
}
void insert(Names &names, const std::string &name, std::size_t size, const std::string &where) {
    if (!names.emplace(name, checked_index(size, where)).second) fail(where, "duplicate id '" + name + "'");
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
    if (!std::filesystem::is_regular_file(path)) fail(where, "asset file does not exist: " + utf8_path(path));
    return path;
}

Mat4 scale_matrix(Vec3 v) {
    Mat4 m = runes::identity_matrix<4>();
    m(0, 0) = v[0];
    m(1, 1) = v[1];
    m(2, 2) = v[2];
    return m;
}
Mat4 rotation(unsigned axis, float degrees) {
    const float radians = degrees * (std::numbers::pi_v<float> / 180.f);
    const float c = std::cos(radians), s = std::sin(radians);
    const unsigned a = (axis + 1) % 3, b = (axis + 2) % 3;
    Mat4 result = runes::identity_matrix<4>();
    result(a, a) = c;
    result(a, b) = -s;
    result(b, a) = s;
    result(b, b) = c;
    return result;
}
Mat4 transform(const Json &value, const std::string &where) {
    Mat4 result = runes::identity_matrix<4>();
    if (value.contains("matrix")) {
        for (const auto key : {"translate", "scale", "rotate_x", "rotate_y", "rotate_z"})
            if (value.contains(key)) fail(where, "matrix and TRS cannot be combined");
        result = runes::matrix_from_rows<4>(array<16>(value.at("matrix"), where + "/matrix"));
    } else {
        if (value.contains("translate")) {
            const auto v = vec3(value.at("translate"), where + "/translate");
            result(0, 3) = v[0];
            result(1, 3) = v[1];
            result(2, 3) = v[2];
        }
        result = result * rotation(2, scalar(value, "rotate_z", 0.f, where)) *
                 rotation(1, scalar(value, "rotate_y", 0.f, where)) *
                 rotation(0, scalar(value, "rotate_x", 0.f, where));
        if (value.contains("scale")) result = result * scale_matrix(vec3(value.at("scale"), where + "/scale"));
    }
    return result;
}
ScaledTransform unit_scaled_transform(const Json &value, float unit, const std::string &where) {
    const auto forward = scale_matrix({unit, unit, unit}) * transform(value, where);
    const auto inverse = guarded<std::exception>([&] { return inverse_affine(forward); }, where);
    return {forward, inverse};
}

Json read_document(const std::filesystem::path &source, const std::string &root, StartupMetrics *metrics) {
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
    return document;
}
} // namespace sowilo::scene_io
