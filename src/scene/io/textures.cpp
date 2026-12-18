#include "texture/adopt_image.hpp"
#include "surface/validation.hpp"
#include "scene/io/scene_parser.hpp"
#include "core/path.hpp"
#include "assets/image_loader.hpp"
#include <stdexcept>

namespace sowilo::scene_io {
namespace {
struct UvMapping {
    Vec2 scale{1, 1};
    Vec2 offset{};
};

UvMapping parse_uv_mapping(const Json &coordinates, const std::string &where) {
    fields(coordinates, {"type", "scale", "offset"}, where);
    if (word(coordinates, "type", where) != "uv_mapping") fail(where + "/type", "only UV mapping is supported");
    UvMapping result;
    if (coordinates.contains("scale")) result.scale = vec2(coordinates.at("scale"), where + "/scale");
    if (coordinates.contains("offset")) result.offset = vec2(coordinates.at("offset"), where + "/offset");
    return result;
}
}

void SceneParser::validate_root(std::uint32_t i, const std::string &where, bool bounded) {
    const auto &range = texture_bounds[i];
    if (bounded && (!reflectance(range.lower) || !reflectance(range.upper)))
        fail(where, "texture root must stay in [0,1]");
    if (validated_texture_roots.insert(i).second)
        guarded([&] { (void)texture_program(scene.textures, i); }, where);
}

FloatTextureRef SceneParser::float_texture(const Json &value, const std::string &key, const std::string &where,
                                           bool bounded) {
    const auto node = reference(texture_names, word(value, key, where), where + "/" + key);
    if (scene.textures[node].value_type != TextureValue::Float) fail(where, key + " requires a float texture");
    validate_root(node, where, bounded);
    return FloatTextureRef{node};
}

ColorTextureRef SceneParser::color_texture(const Json &value, const std::string &key, const std::string &where) {
    const auto node = reference(texture_names, word(value, key, where), where + "/" + key);
    if (scene.textures[node].value_type != TextureValue::Color) fail(where, key + " requires a color texture");
    validate_root(node, where);
    return ColorTextureRef{node};
}

void SceneParser::parse_textures() {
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
        auto texture_value = [&](const Json &value, const std::string &at, bool signed_data = false) {
            if (node.value_type == TextureValue::Color) return signed_data ? vec3(value, at) : color(value, at, false);
            const auto v = number(value, at);
            if (!signed_data && v < 0.f) fail(at, "texture constant must be nonnegative");
            return Vec3{v, v, v};
        };
        const auto type = word(texture, "type", where);
        if (type == "constant") {
            fields(texture, {"id", "type", "value_type", "value"}, where);
            node.value = texture_value(required(texture, "value", where), where + "/value", true);
        } else if (type == "scale" || type == "add") {
            fields(texture, {"id", "type", "value_type", "a", "b"}, where);
            node.operation = type == "scale" ? TextureOperation::Scale : TextureOperation::Add;
            node.first = reference(texture_names, word(texture, "a", where), where + "/a");
            node.second = reference(texture_names, word(texture, "b", where), where + "/b");
        } else if (type == "mix") {
            fields(texture, {"id", "type", "value_type", "a", "b", "weight"}, where);
            node.operation = TextureOperation::Mix;
            node.first = reference(texture_names, word(texture, "a", where), where + "/a");
            node.second = reference(texture_names, word(texture, "b", where), where + "/b");
            node.third = reference(texture_names, word(texture, "weight", where), where + "/weight");
        } else if (type == "power") {
            fields(texture, {"id", "type", "value_type", "input", "exponent"}, where);
            node.operation = TextureOperation::Power;
            node.first = reference(texture_names, word(texture, "input", where), where + "/input");
            node.value = texture_value(required(texture, "exponent", where), where + "/exponent");
        } else if (type == "linearize") {
            fields(texture, {"id", "type", "value_type", "input"}, where);
            node.operation = TextureOperation::Linearize;
            node.first = reference(texture_names, word(texture, "input", where), where + "/input");
        } else if (type == "channel") {
            fields(texture, {"id", "type", "value_type", "input", "channel"}, where);
            node.operation = TextureOperation::Channel;
            node.first = reference(texture_names, word(texture, "input", where), where + "/input");
            const auto channel = word(texture, "channel", where);
            if (channel != "r" && channel != "g" && channel != "b") fail(where, "channel must be r, g or b");
            node.channel = channel == "r" ? 0u : channel == "g" ? 1u : 2u;
        } else if (type == "sqrt") {
            fields(texture, {"id", "type", "value_type", "input"}, where);
            node.operation = TextureOperation::Sqrt;
            node.first = reference(texture_names, word(texture, "input", where), where + "/input");
        } else if (type == "image") {
            fields(texture,
                   {"id", "type", "value_type", "filename", "coordinates", "channel", "encoding", "max_anisotropy"},
                   where);
            ImageTexture image;
            image.name = node.name;
            const auto filename = asset_path(source, required(texture, "filename", where), where);
            const auto encoding = texture.contains("encoding")
                                      ? word(texture, "encoding", where)
                                      : (node.value_type == TextureValue::Float ? "linear" : "srgb");
            if (encoding != "linear" && encoding != "srgb") fail(where, "encoding must be linear or srgb");
            const auto extension = ascii_lowercase(filename.extension().string());
            if (texture.contains("encoding") && encoding == "srgb" && extension != ".png")
                fail(where, "srgb encoding is only supported for PNG images");
            const auto resource_key = utf8_path(std::filesystem::weakly_canonical(filename)) +
                                      (extension == ".png" ? "|" + encoding : "|linear");
            if (image_resources.contains(resource_key))
                image.shared_pixels = image_resources.at(resource_key);
            else {
                auto file = load_image_file(filename, metrics);
                try {
                    auto decoded = adopt_image(std::move(file), extension == ".png" && encoding == "srgb",
                                                          metrics);
                    validate_reflectance(image_statistics(decoded).upper, "image reflectance");
                    decoded.name = std::move(image.name);
                    image = std::move(decoded);
                } catch (const std::invalid_argument &error) {
                    fail(utf8_path(filename), error.what());
                }
                image_resources.emplace(resource_key, checked_index(scene.images.size(), where));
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
            const auto mapping = parse_uv_mapping(required(texture, "coordinates", where), where + "/coordinates");
            if (texture.contains("max_anisotropy")) {
                const auto &limit = texture.at("max_anisotropy");
                if (!limit.is_number_integer() || limit < 1 || limit > 16)
                    fail(where + "/max_anisotropy", "expected an integer in [1,16]");
                image.max_anisotropy = limit.get<std::uint32_t>();
            }
            image.uv_scale = mapping.scale;
            image.uv_offset = mapping.offset;
            node.operation = TextureOperation::Image;
            node.first = checked_index(scene.images.size(), where);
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
                if (result[0] > 1.f || result[1] > 1.f || result[2] > 1.f) fail(at, "reflectance must be in [0,1]");
                return result;
            };
            checker.even = constant("even");
            checker.odd = constant("odd");
            const auto mapping = parse_uv_mapping(required(texture, "coordinates", where), where + "/coordinates");
            checker.uv_scale = mapping.scale;
            checker.uv_offset = mapping.offset;
            node.operation = TextureOperation::Checker;
            node.first = checked_index(scene.checkers.size(), where);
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

} // namespace sowilo::scene_io
