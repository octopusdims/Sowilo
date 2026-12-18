#include "texture/adopt_image.hpp"
#include "scene/scene.hpp"
#include "scene/spectral_validation.hpp"
#include "scene/sppm_validation.hpp"
#include "core/math.hpp"
#include "core/path.hpp"
#include "assets/obj_loader.hpp"
#include "assets/pfm_loader.hpp"
#include "light/environment.hpp"
#include "assets/image_loader.hpp"
#include "medium/density_grid.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/io/IO.h>

#include <nlohmann/json.hpp>
#include <stb_image_write.h>
#include <tinyexr.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

#ifndef SOWILO_SOURCE_DIR
#error SOWILO_SOURCE_DIR must identify the Sowilo source directory
#endif

namespace {
using namespace sowilo;
using Json = nlohmann::json;
int checks = 0;

void check(bool condition, const std::string &message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
bool near(float a, float b, float tolerance = 1e-5f) { return std::abs(a - b) <= tolerance; }
bool near(Vec3 a, Vec3 b, float tolerance = 1e-5f) {
    return near(a[0], b[0], tolerance) && near(a[1], b[1], tolerance) && near(a[2], b[2], tolerance);
}
struct TemporaryDirectory {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("sowilo-scene-tests-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryDirectory() { std::filesystem::create_directories(path); }
    ~TemporaryDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};
void write_text(const std::filesystem::path &path, const std::string &text) {
    std::ofstream stream(path, std::ios::binary);
    stream << text;
    if (!stream) throw std::runtime_error("failed to write test fixture");
}
template <typename Function> void rejects(Function &&function, std::string_view expected) {
    try {
        function();
    } catch (const SceneError &error) {
        check(std::string_view(error.what()).find(expected) != std::string_view::npos,
              "expected error containing '" + std::string(expected) + "', got: " + error.what());
        return;
    }
    throw std::runtime_error("expected rejection containing '" + std::string(expected) + "'");
}
Json read_json(const std::filesystem::path &path) {
    std::ifstream input(path);
    return Json::parse(input);
}
void write_pfm(const std::filesystem::path &path, bool little_endian, float scale) {
    std::ofstream output(path, std::ios::binary);
    output << "PF\n# Synthetic row/endian/scale fixture\n1 2\n" << (little_endian ? -scale : scale) << "\n";
    for (float value : {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (unsigned byte = 0; byte != 4; ++byte) {
            const unsigned shift = (little_endian ? byte : 3u - byte) * 8u;
            output.put(static_cast<char>((bits >> shift) & 0xffu));
        }
    }
}

void test_scene_contracts(const std::filesystem::path &source, const std::filesystem::path &temp) {
    const auto cornell = load_scene(source / "scenes/cornell_box/scene.json");
    check(cornell.meshes.size() == 8 && cornell.instances.size() == 8, "Cornell geometry/instance count");
    check(cornell.materials.size() == 3 && cornell.emitters.size() == 1 && !cornell.environment,
          "Cornell material/light inventory");
    std::size_t triangles = 0;
    for (const auto &mesh : cornell.meshes) triangles += mesh.triangles.size();
    check(triangles == 36, "Cornell quad/box triangle count");
    check(near(cornell.emitters[0].radiance, {16, 15, 13}) && !cornell.emitters[0].double_sided,
          "area emission matches the scene input");
    const auto &light = cornell.instances.back();
    const auto &mesh = cornell.meshes[light.mesh_index];
    const auto tri = mesh.triangles[0];
    const Vec3 a = transform_point(light.object_to_world, mesh.vertices[tri[0]].position);
    const Vec3 b = transform_point(light.object_to_world, mesh.vertices[tri[1]].position);
    const Vec3 c = transform_point(light.object_to_world, mesh.vertices[tri[2]].position);
    check(cross(b - a, c - a)[1] < 0.f, "Cornell ceiling emitter faces the room");
    check(near(cornell.camera.position, {0.f, 1.f, 3.35f}), "camera preserved");
    check(!cornell.meshes[0].vertices[1].has_uv && near(cornell.meshes[0].vertices[1].uv[0], 0.f),
          "generated Cornell geometry must not invent UV coordinates");

    Json document = read_json(source / "scenes/cornell_box/scene.json");
    document["meters_per_unit"] = .01;
    document["instances"][0]["translate"] = {100, 200, 300};
    document["instances"][0]["scale"] = {2, 3, 4};
    const auto path = temp / "units.json";
    write_text(path, document.dump());
    const auto units = load_scene(path);
    check(near(units.camera.position, {0, .01f, .0335f}), "camera units applied once");
    check(near(transform_point(units.instances[0].object_to_world, {1, 1, 1}), {1.02f, 2.03f, 3.04f}),
          "instance scale and translation converted to metres once");
    const Vec3 world = transform_point(units.instances[0].object_to_world, {.2f, .3f, .4f});
    check(near(transform_point(units.instances[0].world_to_object, world), {.2f, .3f, .4f}, 2e-5f),
          "affine inverse roundtrip");
    const Vec3 transformed_normal = transform_normal(units.instances[0].world_to_object, checked_normalize({1, 1, 0}));
    check(near(transformed_normal, checked_normalize({.5f, 1.f / 3.f, 0})), "normal uses inverse transpose");
    check(near(units.meshes[0].vertices[0].position, cornell.meshes[0].vertices[0].position),
          "object-space mesh values remain unchanged by world units");

    auto bad = [&](Json value, std::string_view expected) {
        write_text(temp / "bad.json", value.dump());
        rejects([&] { (void)load_scene(temp / "bad.json"); }, expected);
    };
    const Json clean = read_json(source / "scenes/cornell_box/scene.json");
    for (const auto depth :
         {std::uint64_t{max_path_depth} + 1u, std::uint64_t{1} << 32u, (std::uint64_t{1} << 32u) + max_path_depth}) {
        document = clean;
        document["integrator"]["depth"] = depth;
        bad(document, "/integrator/depth: must not exceed 1024");
    }
    document = clean;
    document["integrator"]["depth"] = std::numeric_limits<std::uint64_t>::max();
    bad(document, "/integrator/depth: expected an unsigned integer");
    document = clean;
    document["meters_per_unit"] = 1e100;
    bad(document, "finite float range");
    auto oversized = clean.dump();
    const auto number_at = oversized.find("\"meters_per_unit\":");
    check(number_at != std::string::npos, "numeric overflow fixture has units");
    const auto value_at = number_at + std::string{"\"meters_per_unit\":"}.size();
    const auto number_end = oversized.find_first_of(",}", value_at);
    oversized.replace(value_at, number_end - value_at, "1" + std::string(1000, '0'));
    write_text(temp / "oversized.json", oversized);
    rejects([&] { (void)load_scene(temp / "oversized.json"); }, "number overflow");
    document = clean;
    const auto geometry_id = document["geometry"][0]["id"];
    document["geometry"][0] = {{"id", geometry_id}, {"type", "obj"}, {"filename", "missing-relative.obj"}};
    bad(document, "asset file does not exist");
    document = clean;
    document["instances"][0]["surface"] = "missing";
    bad(document, "unknown reference");
    document = clean;
    document["surfaces"].push_back(document["surfaces"][0]);
    bad(document, "duplicate id");
    document = clean;
    document["surfaces"][0]["type"] = "glass";
    bad(document, "unsupported surface");
    document = clean;
    document["surfaces"][0]["roughness"] = .2;
    bad(document, "unsupported property");
    document = clean;
    document["media"][0]["type"] = "homogeneous";
    bad(document, "sigma_a");
    document = clean;
    document["meters_per_unit"] = 0;
    bad(document, "must be positive");
    document = clean;
    document["instances"][0]["scale"] = {1, 0, 1};
    bad(document, "invertible");
    document = clean;
    document["instances"][0]["matrix"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    document["instances"][0]["translate"] = {1, 2, 3};
    bad(document, "cannot be combined");
    document = clean;
    document["camera"]["target"] = document["camera"]["origin"];
    bad(document, "nondegenerate frame");
    document = clean;
    document["unknown"] = 1;
    bad(document, "unsupported property");
    document = clean;
    document["lights"] =
        Json::array({{{"id", "point"}, {"type", "point"}, {"position", {1, 2, 3}}, {"intensity", {4, 5, 6}}},
                     {{"id", "spot"},
                      {"type", "spot"},
                      {"position", {0, 2, 0}},
                      {"direction", {0, -1, 0}},
                      {"intensity", {8, 8, 8}}},
                     {{"id", "sun"}, {"type", "directional"}, {"direction", {0, -1, 0}}, {"irradiance", {1, 1, 1}}}});
    write_text(path, document.dump());
    check(load_scene(path).lights.size() == 3, "analytic light types load");
    document["lights"][1]["inner_angle"] = 40;
    bad(document, "spot angles");
    document = clean;
    document["surfaces"] =
        Json::array({{{"id", "metal"},
                      {"type", "conductor"},
                      {"eta", {.2, .5, .9}},
                      {"k", {3, 3, 3}},
                      {"u_roughness", .2},
                      {"v_roughness", .8}},
                     {{"id", "glass"}, {"type", "thindielectric"}, {"ior", 1.5}},
                     {{"id", "blend"}, {"type", "mix"}, {"first", "metal"}, {"second", "glass"}, {"amount", .25}}});
    for (auto &i : document["instances"]) i["surface"] = "blend";
    write_text(path, document.dump());
    check(load_scene(path).materials[2].kind == MaterialKind::Mix, "extended materials load");
    document["surfaces"][2]["first"] = "blend";
    bad(document, "cycle");
    document = clean;
    document["camera"]["type"] = "orthographic";
    document["camera"]["scale"] = 4;
    document["camera"]["shutter_open"] = 0;
    document["camera"]["shutter_close"] = 1;
    document["camera"]["velocity"] = {1, 0, 0};
    document["instances"][0]["velocity"] = {2, 0, 0};
    document["film"]["filter"] = {{"type", "mitchell"}, {"radius", 2}};
    write_text(path, document.dump());
    const auto moving = load_scene(path);
    check(moving.camera.kind == CameraKind::Orthographic && moving.camera.shutter_close == 1 &&
              moving.instances[0].velocity[0] == 2 && moving.film.filter.kind == FilterKind::Mitchell,
          "camera, motion and filter contract");
    document["camera"]["type"] = "panorama";
    write_text(path, document.dump());
    check(load_scene(path).camera.kind == CameraKind::Panorama, "panorama camera loads");
    document["camera"]["shutter_open"] = 2;
    bad(document, "shutter");
    document["camera"]["shutter_open"] = 0;
    document["film"]["filter"]["radius"] = 0;
    bad(document, "/film/filter: filter radius");
    document["film"]["filter"] = {{"type", "mitchell"}};
    for (const auto key : {"radius", "alpha", "b", "c"}) {
        document["film"]["filter"][key] = "invalid";
        bad(document, std::string{"/film/filter/"} + key + ": expected finite number");
        document["film"]["filter"].erase(key);
    }
    document = clean;
    document["format"] = "invalid.scene";
    bad(document, "expected sowilo.scene");
    write_text(temp / "duplicate.json", R"({"format":"sowilo.scene","format":"sowilo.scene"})");
    rejects([&] { (void)load_scene(temp / "duplicate.json"); }, "duplicate JSON key");
    write_text(temp / "syntax.json", "{\n  invalid\n}");
    rejects([&] { (void)load_scene(temp / "syntax.json"); }, "line 2, column");
    rejects([&] { (void)load_scene(temp / "missing.json"); }, "cannot open");

    const auto shaderball = load_scene(source / "scenes/shaderball/scene.json");
    check(shaderball.meshes.size() == 4 && shaderball.instances.size() == 4, "Shaderball instance/mesh preservation");
    check(shaderball.materials.size() == 3 && shaderball.checkers.size() == 1 && shaderball.environment.has_value(),
          "Shaderball shading inventory");
    check(shaderball.materials[1].kind == MaterialKind::Plastic && near(shaderball.materials[1].roughness, .001f) &&
              near(shaderball.materials[1].ior, 1.5f) && !shaderball.materials[1].remap_roughness,
          "plastic parameters preserved");
    check(near(shaderball.checkers[0].even, {.725f, .71f, .68f}) && near(shaderball.checkers[0].uv_scale[0], 20.f),
          "checker values preserved");
    check(shaderball.materials[0].color_texture &&
              shaderball.textures[shaderball.materials[0].color_texture->index].operation ==
                  TextureOperation::Checker &&
              shaderball.instances[2].material_index == 1u,
          "checker and shared material references");
    const auto &v = shaderball.meshes[0].vertices[1];
    check(v.has_normal && v.has_uv && near(v.uv[0], 1.f) && near(v.normal[1], -1.f),
          "OBJ source normal and UV preserved");
    check(shaderball.meshes[3].triangles.size() == 13184, "explicitly repaired Shaderball fixture triangle count");
    const auto &env = *shaderball.environment;
    check(env.image.width == 2048 && env.image.height == 1024, "environment extent preserved");
    const Vec3 x{env.rotation[0], env.rotation[3], env.rotation[6]},
        y{env.rotation[1], env.rotation[4], env.rotation[7]}, z{env.rotation[2], env.rotation[5], env.rotation[8]};
    check(dot(cross(x, y), z) < -.999f, "inherited environment handedness must not be corrected");
    check(env.image.pixels.size() == static_cast<std::size_t>(env.image.width) * env.image.height,
          "environment pixel count");
}

void test_json_structure(const std::filesystem::path &source, const std::filesystem::path &temp) {
    const auto path = temp / "json-structure.json";
    for (const auto input : {R"({"meta":{"x":null,"x":false}})", R"({"meta":[{"x":{},"\u0078":[]}]})",
                             R"({"meta":{"x":[{},{}],"x":0}})", R"({"meta":{"a\u0000b":1,"a\u0000b":2}})"}) {
        write_text(path, input);
        rejects([&] { (void)load_scene(path); }, "duplicate JSON key");
    }
    for (const auto input : {"{", "{\"x\":}", "[{},]", "{} {}", "{\"x\":NaN}", "{\"x\":\"\\uD800\"}"}) {
        write_text(path, input);
        rejects([&] { (void)load_scene(path); }, "parse error");
    }
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    // Exercise nested container pointers across array reallocations, sibling
    // object key scopes, scalar kinds, and a realistically large object array.
    document["meta"] = {
        {"values", {nullptr, true, false, -42, 18446744073709551615ull, 1.25, "text"}},
        {"nested", Json::array({Json::object(), Json::array(), {{"key", {{"key", 1}}}}, {{"key", 2}}})}};
    auto instance = document["instances"][0];
    for (unsigned i = 0; i < 20000; ++i) {
        instance["id"] = "extra-" + std::to_string(i);
        instance["translate"] = {float(i), 0, 0};
        document["instances"].push_back(instance);
    }
    write_text(path, "\xef\xbb\xbf" + document.dump());
    const auto scene = load_scene(path);
    check(scene.instances.size() == document["instances"].size(), "large instance array lost entries");
    check(scene.instances.back().object_to_world(0, 3) == 19999.f, "nested arrays corrupted instance values");
}

void test_assets(const std::filesystem::path &temp) {
    check(checked_index(42, "index") == 42, "valid uint32 index");
    rejects([&] { (void)checked_index(std::numeric_limits<std::uint32_t>::max(), "index"); },
            "too many records for uint32 indices");
    const auto obj = temp / "triangle.obj";
    const std::string prefix = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 2\n";
    write_text(obj, prefix + "f -3/-3/-1 -2/-2/-1 -1/-1/-1\n");
    auto mesh = load_obj(obj);
    check(mesh.vertices.size() == 3 && mesh.triangles.size() == 1, "negative OBJ indices");
    check(near(mesh.vertices[1].position, {1, 0, 0}) && near(mesh.vertices[1].uv[0], 1),
          "OBJ independent attribute streams");
    check(near(mesh.vertices[0].normal[2], 2.f), "loader preserves source normal values");
    write_text(obj, prefix + "f 1/1/1 2/2/1 4/3/1\n");
    rejects([&] { (void)load_obj(obj); }, "out of bounds");
    write_text(obj, prefix + "f 1 2 3 1\n");
    rejects([&] { (void)load_obj(obj); }, "unexpected extra data");
    write_text(obj, prefix + "f 1/1/1 2/2/1 3\n");
    rejects([&] { (void)load_obj(obj); }, "consistently supply");
    for (const auto token : {"1/", "1//", "1/1/", "1/1/1/1"}) {
        write_text(obj, prefix + "f " + token + " 2/2/1 3/3/1\n");
        rejects([&] { (void)load_obj(obj); }, "OBJ");
    }
    write_text(obj, prefix + "usemtl silently-ignored-material\nf 1 2 3\n");
    rejects([&] { (void)load_obj(obj); }, "unsupported OBJ statement");
    write_text(obj, prefix + "f 1 1 3\n");
    rejects([&] { (void)load_obj(obj); }, "triangle.obj:8: degenerate OBJ triangle");
    write_text(obj, "v 0 0 0\nv 1 1 1\nv 2 2 2\nf 1 2 3\n");
    rejects([&] { (void)load_obj(obj); }, "triangle.obj:4: degenerate OBJ triangle");
    write_text(obj, "v 16777216 0 0\nv 16777217 0 0\nv 16777216 1 0\nf 1 2 3\n");
    rejects([&] { (void)load_obj(obj); }, "triangle.obj:4: degenerate OBJ triangle");
    write_text(obj, "v 0 0 0\nv 1 0 0\nv 1 1e-30 0\nf 1 2 3\n");
    check(load_obj(obj).triangles.size() == 1, "tiny nonzero source area must not be discarded with an epsilon");
    write_text(obj, "v 1e30 1e30 0\nv 0 0 0\nv 1 2 0\nf 1 2 3\n");
    check(load_obj(obj).triangles.size() == 1,
          "large coordinate cancellation must not misclassify a nonzero source area");

    for (bool little : {false, true}) {
        const auto pfm = temp / (little ? "little.pfm" : "big.pfm");
        write_pfm(pfm, little, 2.f);
        const auto image = load_pfm(pfm);
        check(image.width == 1 && image.height == 2, "PFM dimensions");
        check(near(image.pixels[0], {8, 10, 12}) && near(image.pixels[1], {2, 4, 6}),
              "PFM endianness, scale and row orientation");
    }
    write_text(temp / "truncated.pfm", "PF\n1 1\n-1\n");
    rejects([&] { (void)load_pfm(temp / "truncated.pfm"); }, "truncated PFM pixels");
    write_text(temp / "invalid.pfm", "PF\n1 1\n0\n");
    rejects([&] { (void)load_pfm(temp / "invalid.pfm"); }, "invalid PFM scale");
}
void test_weighted_normals(const std::filesystem::path &source, const std::filesystem::path &temp) {
    const auto obj = temp / "weighted.obj";
    write_text(obj, "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 0\nvn 1 0 2\nvn 0 3 4\nf 1//1 2//2 3//3\n");
    rejects([&] { (void)load_obj(obj); }, "nonzero length");
    const auto mesh = load_obj(obj, true);
    check(mesh.preserve_normal_magnitude && mesh.vertices[0].has_normal && near(mesh.vertices[0].normal, {}),
          "weighted OBJ retains explicit zero normals and mode");
    check(near(mesh.vertices[1].normal, {1, 0, 2}) && near(mesh.vertices[2].normal, {0, 3, 4}),
          "weighted OBJ retains interpolation magnitudes");
    Mat4 inverse = runes::identity_matrix<4>();
    inverse(0, 0) = -.5f;
    inverse(1, 1) = 2.f;
    inverse(2, 2) = .25f;
    inverse(1, 0) = .3f;
    check(near(transform_normal_unnormalized(inverse, {2, 3, 4}), {-.1f, 6, 1}),
          "weighted normal uses inverse transpose without normalization");
    check(near(transform_normal_unnormalized(inverse, {}), {}), "weighted zero normal survives transform");

    auto document = read_json(source / "scenes/cornell_box/scene.json");
    const auto geometry_id = document["geometry"][0]["id"];
    document["geometry"][0] = {
        {"id", geometry_id}, {"type", "obj"}, {"filename", "weighted.obj"}, {"normal", "source_weighted"}};
    const auto path = temp / "weighted.json";
    write_text(path, document.dump());
    check(load_scene(path).meshes[0].preserve_normal_magnitude, "scene selects source-weighted interpolation");
    document["geometry"][0]["normal"] = "source";
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "nonzero length");
    document["geometry"][0]["normal"] = "regenerate";
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "source or source_weighted");
    write_text(obj, "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn nan 0 0\nf 1//1 2//1 3//1\n");
    rejects([&] { (void)load_obj(obj, true); }, "finite OBJ vector");
}
void test_uv_mapping(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    write_pfm(temp / "uv.pfm", true, .1f);
    const auto path = temp / "uv.json";
    const Json constant = {{"type", "constant"}, {"value_type", "color"}, {"value", {.2, .3, .4}}};
    for (const auto type : {"image", "checker"}) {
        Json texture = {{"id", "mapped"}, {"type", type}, {"coordinates", {{"type", "uv_mapping"}}}};
        if (std::string_view(type) == "image")
            texture["filename"] = "uv.pfm";
        else {
            texture["even"] = constant;
            texture["odd"] = constant;
        }
        const auto clean = texture;
        auto load = [&] {
            document["textures"] = Json::array({texture});
            write_text(path, document.dump());
            return load_scene(path);
        };
        auto mapping_is = [&](Vec2 scale, Vec2 offset) {
            const auto scene = load();
            const auto actual_scale = scene.images.empty() ? scene.checkers[0].uv_scale : scene.images[0].uv_scale;
            const auto actual_offset = scene.images.empty() ? scene.checkers[0].uv_offset : scene.images[0].uv_offset;
            check(near(actual_scale[0], scale[0]) && near(actual_scale[1], scale[1]) &&
                      near(actual_offset[0], offset[0]) && near(actual_offset[1], offset[1]),
                  std::string(type) + " UV mapping values");
        };
        auto rejects_at = [&](const std::string &diagnostic) {
            try {
                (void)load();
            } catch (const SceneError &error) {
                const auto expected = utf8_path(path) + "/textures/mapped/coordinates" + diagnostic;
                check(error.what() == expected, "expected exact diagnostic '" + expected + "', got: " + error.what());
                texture = clean;
                return;
            }
            throw std::runtime_error("expected UV mapping rejection");
        };
        mapping_is({1, 1}, {});
        texture["coordinates"]["scale"] = {2, -3};
        texture["coordinates"]["offset"] = {.1, -.2};
        mapping_is({2, -3}, {.1f, -.2f});
        texture = clean;
        for (const auto key : {"scale", "offset"}) {
            texture["coordinates"][key] = {1, "invalid"};
            rejects_at(std::string{"/"} + key + "/1: expected finite number");
            texture["coordinates"][key] = {1};
            rejects_at(std::string{"/"} + key + ": expected array of 2 numbers");
        }
        texture["coordinates"].erase("type");
        rejects_at("/type: required property is missing");
        texture["coordinates"]["type"] = "invalid";
        rejects_at("/type: only UV mapping is supported");
        texture.erase("coordinates");
        rejects_at(": required property is missing");
    }
}

void test_image_texture(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    write_pfm(temp / "reflectance.pfm", true, .1f);
    document["textures"] =
        Json::array({{{"id", "image"},
                      {"type", "image"},
                      {"filename", "reflectance.pfm"},
                      {"coordinates", {{"type", "uv_mapping"}, {"scale", {2, -3}}, {"offset", {.1, .2}}}}}});
    document["surfaces"][0]["color_texture"] = "image";
    const auto path = temp / "image.json";
    write_text(path, document.dump());
    const auto scene = load_scene(path);
    check(scene.images.size() == 1 && scene.materials[0].color_texture &&
              scene.textures[scene.materials[0].color_texture->index].operation == TextureOperation::Image,
          "image references are separate from checkers");
    check(near(scene.images[0].pixel(0), {.4f, .5f, .6f}), "image loader preserves linear RGB and orientation");
    check(near(scene.images[0].uv_scale[1], -3) && near(scene.images[0].uv_offset[0], .1f),
          "image UV mapping preserved");
    check(scene.images[0].max_anisotropy == 1, "existing scenes default to trilinear");
    document["textures"][0]["max_anisotropy"] = 8;
    write_text(path, document.dump());
    check(load_scene(path).images[0].max_anisotropy == 8, "filter limit survives decoding");
    for (const Json &bad : Json::array({0, 17, 2.5})) {
        document["textures"][0]["max_anisotropy"] = bad;
        write_text(path, document.dump());
        rejects([&] { (void)load_scene(path); }, "max_anisotropy");
    }
    document["textures"][0].erase("max_anisotropy");
    document["textures"].push_back(document["textures"][0]);
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "duplicate id");
    document["textures"].erase(1);
    write_pfm(temp / "reflectance.pfm", true, 1.f);
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "image reflectance");
}
void test_reflectance_formats(const std::filesystem::path &source, const std::filesystem::path &temp) {
    const unsigned char png_bytes[] = {255, 0, 0};
    const auto png = temp / "red.png";
    check(stbi_write_png(png.string().c_str(), 1, 1, 3, png_bytes, 3) != 0, "write PNG fixture");
    const auto png_image = adopt_image(load_image_file(png), true);
    check(png_image.image.width == 1 && png_image.image.height == 1 && near(png_image.pixel(0), {1, 0, 0}),
          "PNG sRGB 255 decodes to linear reflectance 1");
    check(!png_image.has_alpha(), "RGB PNG must not fabricate an alpha plane");
    const float exr_rgb[] = {.25f, .5f, 1.f};
    const auto exr = temp / "linear.exr";
    const char *error = nullptr;
    check(SaveEXR(exr_rgb, 1, 1, 3, 0, exr.string().c_str(), &error) == TINYEXR_SUCCESS, "write EXR fixture");
    // Exercise header parsing and pixel decoding failures after a valid EXR version.
    for (const auto retained_bytes : {std::uintmax_t{8}, std::filesystem::file_size(exr) - 1}) {
        const auto truncated = temp / "truncated.exr";
        std::filesystem::copy_file(exr, truncated, std::filesystem::copy_options::overwrite_existing);
        std::filesystem::resize_file(truncated, retained_bytes);
        rejects([&] { (void)load_image_file(truncated); }, "truncated.exr");
    }
    const auto exr_image = adopt_image(load_image_file(exr), false);
    check(exr_image.image.width == 1 && exr_image.image.height == 1 && near(exr_image.pixel(0), {.25f, .5f, 1.f}),
          "EXR keeps linear reflectance");
    check(!exr_image.has_alpha(), "RGB EXR must not fabricate an alpha plane");
    const float exr_rgba[] = {.25f, .5f, 1.f, .375f};
    const auto alpha_exr = temp / "alpha.exr";
    check(SaveEXR(exr_rgba, 1, 1, 4, 0, alpha_exr.string().c_str(), &error) == TINYEXR_SUCCESS,
          "write RGBA EXR fixture");
    const auto decoded_alpha = adopt_image(load_image_file(alpha_exr), false);
    check(decoded_alpha.has_alpha() && decoded_alpha.alpha_pixels().size() == 1 &&
              near(decoded_alpha.coverage(0), .375f),
          "EXR alpha remains linear");
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    document["textures"] = Json::array(
        {{{"id", "png"}, {"type", "image"}, {"filename", "red.png"}, {"coordinates", {{"type", "uv_mapping"}}}}});
    document["surfaces"][0]["color_texture"] = "png";
    const auto path = temp / "png.json";
    write_text(path, document.dump());
    const auto scene = load_scene(path);
    check(scene.images.size() == 1 && near(scene.images[0].pixel(0), {1, 0, 0}), "scene image textures accept PNG");
    write_text(temp / "hdr.exr", "not-an-exr");
    rejects([&] { (void)load_image_file(temp / "hdr.exr"); }, "EXR");
    write_text(temp / "photo.jpg", "jpeg");
    rejects([&] { (void)load_image_file(temp / "photo.jpg"); }, "only PFM, PNG and EXR");
    const float bright[] = {2.f, 0.f, 0.f};
    check(SaveEXR(bright, 1, 1, 3, 0, (temp / "bright.exr").string().c_str(), &error) == TINYEXR_SUCCESS,
          "write HDR EXR fixture");
    const auto bright_file = load_image_file(temp / "bright.exr");
    check(near(bright_file.pixels[0], {2, 0, 0}), "reflectance loader retains values above one");
    check(near(adopt_image(bright_file, false).pixel(0), {2, 0, 0}), "generic image adoption retains HDR");
    check(near(load_radiance_image(temp / "bright.exr").pixels[0], {2, 0, 0}), "radiance EXR retains values above one");
    document["environment"] = {{"type", "image"}, {"filename", "bright.exr"}, {"projection", "equal_area"}};
    write_text(path, document.dump());
    const auto hdr = load_scene(path).environment;
    check(hdr && hdr->projection == EnvironmentProjection::EqualArea && near(hdr->image.pixels[0], {2, 0, 0}),
          "equal-area EXR environment loads without a reflectance clamp");
    document["environment"]["rotation"] = {
        0.7071598122065479, -0.7071598122065479, 0, 0.7071067811865476, 0.7071067811865476, 0, 0, 0, 1};
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "rotation must be orthonormal");
    document["environment"].erase("rotation");
    document["environment"]["projection"] = "cube";
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "projection must be");
    const float negative[] = {-1, 0, 0};
    check(SaveEXR(negative, 1, 1, 3, 0, (temp / "negative.exr").string().c_str(), &error) == TINYEXR_SUCCESS,
          "write negative EXR");
    const auto negative_image = load_radiance_image(temp / "negative.exr");
    check(near(negative_image.pixels[0], {-1, 0, 0}), "radiance loader retains negative pixels");
    try {
        validate_environment_radiance(negative_image);
        throw std::runtime_error("expected radiance rejection");
    } catch (const std::invalid_argument &error) {
        check(std::string_view(error.what()).find("radiance must be finite and nonnegative") != std::string_view::npos,
              "environment radiance rejection kept its message");
    }
    document["environment"] = {{"type", "image"}, {"filename", "negative.exr"}};
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "radiance must be finite and nonnegative");
}
void test_delta_surfaces(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    document["surfaces"].push_back({{"id", "surface::glass"}, {"type", "dielectric"}, {"ior", 1.5}});
    document["surfaces"].push_back({{"id", "surface::silver"},
                                    {"type", "conductor"},
                                    {"eta", {0.155, 0.142, 0.135}},
                                    {"k", {3.602, 4.183, 4.439}}});
    const auto path = temp / "delta.json";
    write_text(path, document.dump());
    const auto scene = load_scene(path);
    check(scene.materials.size() == 5, "delta surfaces append to the Cornell inventory");
    check(scene.materials[3].kind == MaterialKind::Dielectric && near(scene.materials[3].ior, 1.5f) &&
              scene.materials[3].roughness == 0.f,
          "dielectric IOR preserved as a smooth interface");
    check(scene.materials[4].kind == MaterialKind::Conductor && near(scene.materials[4].eta, {.155f, .142f, .135f}) &&
              near(scene.materials[4].k, {3.602f, 4.183f, 4.439f}),
          "conductor RGB eta/k preserved");
    document["surfaces"].back()["roughness"] = 0.2;
    write_text(path, document.dump());
    check(near(load_scene(path).materials.back().roughness, .2f), "rough conductor scene parameter");
    auto &metal = document["surfaces"].back();
    metal["film_ior"] = 1.13;
    metal["film_thickness_nm"] = 300;
    write_text(path, document.dump());
    const auto coated = load_scene(path).materials.back();
    check(near(coated.film_ior, 1.13f) && near(coated.film_thickness_nm, 300.f), "conductor film");
    metal["film_thickness_nm"] = -1;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "film_thickness_nm");
    metal["film_thickness_nm"] = 0;
    metal["film_ior"] = .9;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "film_ior");
    metal.erase("film_ior");
    document["surfaces"].back()["roughness"] = -0.2;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "roughness");
    document = read_json(source / "scenes/cornell_box/scene.json");
    document["surfaces"][0] = {
        {"id", "surface::white"}, {"type", "conductor"}, {"eta", {0.155, 0.142, 0.135}}, {"k", {-1, 0, 0}}};
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "conductor k");
}
void test_diffuse_transmission(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    const auto path = temp / "transmission.json";
    document["surfaces"][1] = {{"id", document["surfaces"][1]["id"]}, {"type", "diffusetransmission"}};
    write_text(path, document.dump());
    const auto defaults = load_scene(path).materials[1];
    check(defaults.kind == MaterialKind::DiffuseTransmission && near(defaults.color, {.25f, .25f, .25f}) &&
              near(defaults.transmittance, {.25f, .25f, .25f}) && defaults.diffuse_scale == 1,
          "diffuse transmission defaults");
    document["textures"] =
        Json::array({{{"id", "leaf"}, {"type", "constant"}, {"value_type", "color"}, {"value", {.2, .5, .7}}}});
    document["surfaces"][1]["transmittance_texture"] = "leaf";
    document["surfaces"][1]["scale"] = .5;
    write_text(path, document.dump());
    const auto leaf = load_scene(path).materials[1];
    check(leaf.transmittance_texture && leaf.transmittance_texture->index == 0 && leaf.diffuse_scale == .5f,
          "typed transmittance texture and scale");
    document["surfaces"][1]["scale"] = -1;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "diffuse scale");
    document["surfaces"][1]["scale"] = 1;
    document["textures"][0]["value_type"] = "float";
    document["textures"][0]["value"] = .2;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "transmittance_texture requires a color");
}
void test_layered_materials(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    const auto path = temp / "layered.json";
    const auto id = document["surfaces"][1]["id"];
    document["surfaces"][1] = {
        {"id", id}, {"type", "coateddiffuse"}, {"roughness", 0}, {"albedo", {.2, .4, .6}}, {"g", .3}};
    write_text(path, document.dump());
    const auto diffuse = load_scene(path).materials[1];
    check(diffuse.roughness == 0 && near(diffuse.layer_albedo, {.2f, .4f, .6f}) && near(diffuse.phase_g, .3f),
          "smooth scattering coat parameters");
    document["surfaces"][1] = {
        {"id", id}, {"type", "coatedconductor"}, {"substrate_roughness", .3}, {"eta", {.3, .6, .9}}, {"k", {3, 4, 5}}};
    write_text(path, document.dump());
    const auto metal = load_scene(path).materials[1];
    check(metal.kind == MaterialKind::CoatedConductor && metal.roughness == 0 && metal.ior == 1.5f &&
              metal.thickness == .01f && metal.substrate_roughness == .3f,
          "coated conductor preserves distinct interface and substrate");
    document["surfaces"][1].erase("eta");
    document["surfaces"][1].erase("k");
    document["textures"] = Json::array({{{"id", "reflectance"}, {"type", "constant"}, {"value", {.2, .4, .6}}}});
    document["surfaces"][1]["reflectance_texture"] = "reflectance";
    write_text(path, document.dump());
    const auto textured = load_scene(path).materials[1];
    check(textured.conductor_reflectance && textured.color_texture && textured.color_texture->index == 0,
          "coated conductor reflectance texture");
    document["surfaces"][1]["eta"] = {1, 1, 1};
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "eta/k or reflectance");
    document["surfaces"][1].erase("eta");
    document["surfaces"][1]["substrate_roughness"] = 0;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "rough substrate");
    document["surfaces"][1]["substrate_roughness"] = .3;
    document["surfaces"][1]["g"] = 2;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "phase g");
}
void test_general_layer_stacks(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto doc = read_json(source / "scenes/cornell_box/scene.json");
    const auto path = temp / "general-layered.json";
    const auto base = doc["surfaces"][1]["id"].get<std::string>();
    doc["surfaces"].push_back({{"id", "coat-entry"}, {"type", "dielectric"}, {"ior", 1.5}, {"roughness", 0}});
    doc["surfaces"].push_back({{"id", "stack"},
                               {"type", "layered"},
                               {"interfaces", {"coat-entry", base}},
                               {"slabs", Json::array({{{"thickness", .2}, {"albedo", {.1, .2, .3}}, {"g", .4}}})}});
    write_text(path, doc.dump());
    auto scene = load_scene(path);
    const auto &m = scene.materials.back();
    check(m.kind == MaterialKind::Layered && m.interfaces.size() == 2 && m.slabs.size() == 1,
          "explicit layered graph parsed");
    check(near(m.slabs[0].thickness, .2f) && near(m.slabs[0].albedo, {.1f, .2f, .3f}), "slab parameters parsed");
    doc["surfaces"].back()["slabs"] = Json::array();
    write_text(path, doc.dump());
    rejects([&] { (void)load_scene(path); }, "N-1 slabs");
    doc["surfaces"].back()["slabs"] = Json::array({Json::object()});
    doc["surfaces"].back()["interfaces"][1] = "stack";
    write_text(path, doc.dump());
    rejects([&] { (void)load_scene(path); }, "cycle");
    doc["surfaces"].back()["interfaces"][1] = "missing";
    write_text(path, doc.dump());
    rejects([&] { (void)load_scene(path); }, "missing");
    doc["surfaces"].back()["interfaces"][1] = base;
    doc["surfaces"].back()["slabs"][0]["thickness"] = -1;
    write_text(path, doc.dump());
    rejects([&] { (void)load_scene(path); }, "slab thickness");
    doc["surfaces"].back()["interfaces"] = {"coat-entry"};
    doc["surfaces"].back()["slabs"] = Json::array();
    doc["media"].push_back(
        {{"id", "layer-glass"}, {"type", "homogeneous"}, {"ior", 1.5}, {"sigma_a", {0, 0, 0}}, {"sigma_s", {0, 0, 0}}});
    doc["instances"][0]["surface"] = "stack";
    doc["instances"][0]["interior"] = "layer-glass";
    doc["instances"][0]["exterior"] = "medium::vacuum";
    write_text(path, doc.dump());
    check(load_scene(path).instances[0].medium_interface.has_value(), "matching layered scene boundary accepted");
    const auto mix_index = doc["surfaces"].size();
    doc["surfaces"].push_back({{"id", "mixed-stack"}, {"type", "mix"}, {"first", "stack"}, {"second", base}});
    doc["instances"][0]["surface"] = "mixed-stack";
    write_text(path, doc.dump());
    check(load_scene(path).instances[0].medium_interface.has_value(), "mixed layered endpoint boundary accepted");
    doc["media"].back()["ior"] = 1.4;
    write_text(path, doc.dump());
    rejects([&] { (void)load_scene(path); }, "endpoint IOR");
    doc["surfaces"].push_back({{"id", "other-glass"}, {"type", "dielectric"}, {"ior", 1.3}});
    doc["surfaces"][mix_index]["second"] = "other-glass";
    write_text(path, doc.dump());
    rejects([&] { (void)load_scene(path); }, "single transmission IOR");
    doc["instances"][0].erase("interior");
    doc["instances"][0].erase("exterior");
    write_text(path, doc.dump());
    check(load_scene(path).materials.back().ior == 1.3f, "ordinary mix accepts different glass IORs");
}

void test_alpha_textures(const std::filesystem::path &source, const std::filesystem::path &temp) {
    const auto path = temp / "alpha.json";
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    document["textures"] =
        Json::array({{{"id", "cutout"}, {"type", "constant"}, {"value_type", "float"}, {"value", .5}}});
    document["surfaces"][1]["alpha_texture"] = "cutout";
    write_text(path, document.dump());
    const auto scene = load_scene(path);
    check(scene.materials[1].alpha_texture && scene.materials[1].alpha_texture->index == 0u,
          "surface alpha_texture parsed");
    check(scene.textures[0].value_type == TextureValue::Float, "alpha texture stays scalar");
    document["instances"][0]["alpha_texture"] = "cutout";
    write_text(path, document.dump());
    check(load_scene(path).instances[0].alpha_texture.has_value(), "instance alpha override parsed");
    document["surfaces"][0]["alpha_texture"] = "cutout";
    write_text(path, document.dump());
    check(load_scene(path).materials[0].alpha_texture.has_value(), "cutout area emitter parsed");
    document["surfaces"][0].erase("alpha_texture");
    document["textures"][0]["value_type"] = "color";
    document["textures"][0]["value"] = {.5, .5, .5};
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "alpha_texture requires a float texture");
    document["surfaces"][1].erase("alpha_texture");
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "alpha_texture requires a float texture");
    document["instances"][0]["alpha_texture"] = "missing";
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "unknown reference 'missing'");

    const unsigned char rgba[16] = {0, 0, 0, 64, 0, 0, 0, 128, 0, 0, 0, 192, 0, 0, 0, 255};
    check(stbi_write_png((temp / "alpha.png").string().c_str(), 2, 2, 4, rgba, 8) != 0, "write alpha PNG fixture");
    document = read_json(source / "scenes/cornell_box/scene.json");
    document["textures"] = Json::array({{{"id", "coverage"},
                                         {"type", "image"},
                                         {"filename", "alpha.png"},
                                         {"value_type", "float"},
                                         {"channel", "alpha"},
                                         {"coordinates", {{"type", "uv_mapping"}}}}});
    document["surfaces"][1]["alpha_texture"] = "coverage";
    write_text(path, document.dump());
    const auto alpha_scene = load_scene(path);
    check(alpha_scene.textures[0].channel == 4 && alpha_scene.materials[1].alpha_texture->index == 0u,
          "float image channel alpha parsed for cutouts");
    check(alpha_scene.images[0].has_alpha() && alpha_scene.images[0].pixel_count() == 4 &&
              near(alpha_scene.images[0].coverage(3), 1.f),
          "PNG alpha plane decoded linear");
    check(near(alpha_scene.images[0].coverage(0), 64.f / 255.f), "PNG coverage is not sRGB decoded");
    document["textures"][0]["channel"] = "luminance";
    write_text(path, document.dump());
    check(load_scene(path).textures[0].channel == 3, "channel luminance still parses");
    document["textures"][0]["channel"] = "alpha";
    write_pfm(temp / "reflectance.pfm", true, .1f);
    document["textures"][0]["filename"] = "reflectance.pfm";
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "alpha plane");
    document = read_json(source / "scenes/cornell_box/scene.json");
    document["surfaces"][0]["alpah_texture"] = "cutout";
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "unsupported property");
}
void test_camera(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    document["meters_per_unit"] = .01;
    document["camera"] = {{"type", "perspective"},   {"origin", {0, 0, 3}},
                          {"target", {0, 0, 0}},     {"fov", 50},
                          {"horizontal_flip", true}, {"screen_window", {-.5, 1.5, -.25, 1.}},
                          {"lens_radius", .5},       {"focal_distance", 10}};
    const auto path = temp / "camera.json";
    write_text(path, document.dump());
    const auto camera = load_scene(path).camera;
    check(camera.horizontal_flip && camera.screen_window && near((*camera.screen_window)[0], -.5f),
          "camera crop and handedness parsed");
    check(near(camera.lens_radius, .005f) && near(camera.focal_distance, .1f),
          "lens and focus distances scale with scene units");
    document["camera"]["screen_window"] = {1, 0, -1, 1};
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "screen window");
    document["camera"].erase("screen_window");
    document["camera"]["focal_distance"] = 0;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "focal distance");
    document["camera"]["focal_distance"] = 10;
    document["camera"]["type"] = "pinhole";
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "zero lens radius");
}
void test_film(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    document["film"] = {{"resolution", {1120, 986}}, {"iso", 150}, {"white_balance", 9000}, {"max_component", 20}};
    const auto path = temp / "film.json";
    write_text(path, document.dump());
    const auto film = load_scene(path).film;
    check(film.resolution == std::array<std::uint32_t, 2>{1120, 986} && film.iso == 150.f &&
              film.white_balance == 9000.f && film.max_component == 20.f,
          "source film controls parsed");
    const auto clean = document;
    for (auto bad :
         {Json::array({0, 1}), Json::array({3.5, 2}), Json::array({4294967296ull, 1}), Json::array({65536, 65536})}) {
        document = clean;
        document["film"]["resolution"] = bad;
        write_text(path, document.dump());
        rejects([&] { (void)load_scene(path); }, "resolution");
    }
    for (const auto &[key, value] :
         std::array<std::pair<const char *, float>, 3>{{{"iso", 0}, {"white_balance", 3500}, {"max_component", -1}}}) {
        document = clean;
        document["film"][key] = value;
        write_text(path, document.dump());
        rejects([&] { (void)load_scene(path); }, "film");
    }
}
void test_scene_render(const std::filesystem::path &temp) {
    Json document{
        {"format", "sowilo.scene"},
        {"integrator",
         {{"type", "path"}, {"spp", 12}, {"depth", 2}, {"seed", 7}, {"sampler", "sobol"}, {"transmittance", "rrt"}}},
        {"camera", {{"type", "pinhole"}, {"origin", {0, 0, -1}}, {"target", {0, 0, 1}}}},
        {"media",
         Json::array({{{"id", "fog"}, {"type", "homogeneous"}, {"sigma_a", {0, 0, 0}}, {"sigma_s", {0, 0, 0}}}})},
        {"volumes", Json::array({{{"id", "region"}, {"medium", "fog"}, {"min", {0, 0, 0}}, {"max", {1, 1, 1}}}})},
        {"film", {{"file", "frames/box.exr"}, {"tone", "reinhard"}, {"exposure", -1.5}, {"aovs", {"shadow", "ns"}}}}};
    const auto path = temp / "render.json";
    write_text(path, document.dump());
    const auto scene = load_scene(path);
    check(scene.spp == 12 && scene.settings.depth == 2 && scene.settings.seed == 7 &&
              scene.settings.sampler == SamplerKind::Sobol &&
              scene.settings.transmittance == TransmittanceKind::ResidualRatio,
          "integrator render settings parsed");
    check(scene.output_file && scene.output_file->filename() == "box.exr" &&
              scene.display.mapping == ToneMapping::Reinhard && scene.display.exposure_ev == -1.5f &&
              scene.aovs == (aov_bit(Aov::Shadow) | aov_bit(Aov::Ns)),
          "film output settings parsed");
    const auto clean = document;
    check(!scene.settings.mnee, "default path must not enable manifold estimation");
    document["integrator"]["mnee"] = true;
    document["geometry"] = Json::array({{{"id", "plate"}, {"type", "box"}, {"min", {-1, -1, 2}}, {"max", {1, 1, 3}}}});
    document["surfaces"] = Json::array({{{"id", "glass"}, {"type", "dielectric"}, {"ior", 1.5}}});
    document["instances"] =
        Json::array({{{"id", "plate"}, {"geometry", "plate"}, {"surface", "glass"}, {"mnee_caster", true}}});
    write_text(path, document.dump());
    const auto enabled = load_scene(path);
    check(enabled.settings.mnee && enabled.instances.front().mnee_caster, "explicit MNEE settings");
    document["integrator"]["mnee"] = 1;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "mnee");
    for (const auto key :
         {"manifold_seed_points", "manifold_method", "sms_trial_batch", "manifold_statistics", "ray_steps",
          "series_order", "urm_capacity", "functional_guide", "volume_control_resolution", "volume_sampling",
          "volume_direct_sampling", "volume_direction_guide", "volume_control", "volume_control_grid"}) {
        document = clean;
        document["integrator"][key] = false;
        write_text(path, document.dump());
        rejects([&] { (void)load_scene(path); }, key);
    }
    for (const auto value : {"rdt", "rm-midpoint", "ps-single", "urm"}) {
        document = clean;
        document["integrator"]["transmittance"] = value;
        write_text(path, document.dump());
        rejects([&] { (void)load_scene(path); }, "transmittance");
    }
    document = clean;
    document["integrator"]["spp"] = 0;
    write_text(path, document.dump());
    rejects([&] { (void)load_scene(path); }, "positive");
}

void test_sppm_scene(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    document["meters_per_unit"] = .25;
    auto &settings = document["integrator"];
    settings = {{"type", "sppm"}, {"initial_radius", .25}, {"photons_per_iteration", 325}, {"sppm_alpha", .75}};
    const auto path = temp / "sppm.json";
    auto load = [&] {
        write_text(path, document.dump());
        return load_scene(path);
    };
    const auto scene = load();
    check(scene.settings.integrator == IntegratorKind::Sppm && scene.settings.photons_per_iteration == 325 &&
              scene.settings.initial_radius == .0625f && scene.settings.sppm_alpha == .75f,
          "SPPM settings and scene radius units");
    validate_sppm_scene(scene, scene.settings);
    const Json bad_fields{
        {"initial_radius", 0}, {"photons_per_iteration", 4294967296ull}, {"sppm_alpha", 1}, {"type", "ppm"}};
    for (const auto &[key, value] : bad_fields.items()) {
        auto saved = settings[key];
        settings[key] = value;
        rejects([&] { (void)load(); }, key);
        settings[key] = saved;
    }
    auto reject_feature = [&](auto change, std::string_view reason) {
        auto invalid = scene;
        change(invalid);
        try {
            validate_sppm_scene(invalid, invalid.settings);
        } catch (const std::invalid_argument &e) {
            check(std::string_view{e.what()}.contains(reason), "unexpected SPPM scene rejection");
            return;
        }
        throw std::runtime_error("accepted unsupported SPPM scene feature");
    };
    reject_feature([](auto &s) { s.camera.velocity[1] = 1.f; }, "static camera");
    reject_feature([](auto &s) { s.instances[0].velocity[0] = 1.f; }, "static geometry");
    reject_feature([](auto &s) { s.media[0].kind = MediumKind::Homogeneous; }, "vacuum");
    reject_feature([](auto &s) { s.instances[0].medium_interface.emplace(); }, "medium interfaces");
    reject_feature([](auto &s) { s.instances[0].light_link_mask = 1u; }, "light links");
    reject_feature([](auto &s) { s.lights.emplace_back().kind = AnalyticLightKind::Spot; }, "point and area");
    reject_feature([](auto &s) { s.materials[0].kind = MaterialKind::Mix; }, "material");
    reject_feature([](auto &s) { s.instances[0].alpha_texture.emplace(); }, "cutouts");
}

void test_spectral_scene(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    const auto path = temp / "spectral.json";
    auto load = [&] {
        write_text(path, document.dump());
        return load_scene(path);
    };
    auto rejects_mode = [&](const HostScene &scene, ColorMode mode, std::string_view reason) {
        try {
            validate_scene_color_mode(scene, mode);
        } catch (const std::invalid_argument &error) {
            check(std::string_view(error.what()).contains(reason), "unexpected color mode rejection");
            return;
        }
        throw std::runtime_error("expected color mode rejection");
    };
    const auto base = document;
    const Json spectrum{{"samples", {{420, .1}, {520, .7}, {720, .2}}}};
    const Json eta{{"samples", {{360, .25}, {830, .4}}}};
    const Json k{{"samples", {{360, 3}, {830, 4}}}};
    document["integrator"]["color_mode"] = "spectral";
    document["surfaces"][0]["color"] = spectrum;
    document["surfaces"].push_back({{"id", "glass"}, {"type", "dielectric"}, {"ior", 1.5}, {"abbe_number", 50}});
    document["surfaces"].push_back({{"id", "metal"}, {"type", "conductor"}, {"eta", eta}, {"k", k}});
    document["surfaces"].push_back({{"id", "leaf"}, {"type", "diffusetransmission"}, {"transmittance", spectrum}});
    document["area_emitters"][0]["radiance"] = spectrum;
    document["lights"] =
        Json::array({{{"id", "spot"},
                      {"type", "spot"},
                      {"position", {0, 2, 0}},
                      {"direction", {0, -1, 0}},
                      {"intensity", spectrum}},
                     {{"id", "sun"}, {"type", "directional"}, {"direction", {0, -1, 0}}, {"irradiance", spectrum}}});
    const auto spectral = document;
    const auto scene = load();
    check(scene.settings.color_mode == ColorMode::Spectral, "scene spectral mode parsed");
    const auto &matte = scene.materials[0];
    check(matte.color_spectrum && matte.color_spectrum->knots.size() == 3 && matte.color_spectrum->knots[1][0] == 520,
          "native color keeps its wavelength samples");
    check(scene.materials[3].abbe_number == 50.f && scene.materials[4].eta_spectrum && scene.materials[4].k_spectrum &&
              scene.materials[5].transmittance_spectrum,
          "native material parameters parsed");
    check(scene.emitters[0].radiance_spectrum && scene.lights[0].intensity_spectrum &&
              scene.lights[1].intensity_spectrum,
          "native emitter parameters parsed");
    validate_scene_color_mode(scene, ColorMode::Spectral);
    rejects_mode(scene, ColorMode::Rgb, "material 'surface::white'/color requires spectral color mode");
    HostScene native_parameters;
    native_parameters.materials = {scene.materials[3]};
    rejects_mode(native_parameters, ColorMode::Rgb, "material 'glass'/abbe_number requires spectral color mode");
    native_parameters.materials.clear();
    native_parameters.emitters = scene.emitters;
    rejects_mode(native_parameters, ColorMode::Rgb, "'/radiance requires spectral color mode");
    native_parameters.emitters.clear();
    native_parameters.lights = {scene.lights[1]};
    rejects_mode(native_parameters, ColorMode::Rgb, "light 'sun'/irradiance requires spectral color mode");

    document["integrator"].erase("color_mode");
    const auto cli_override = load();
    check(cli_override.settings.color_mode == ColorMode::Rgb, "native scene loads independently of the effective mode");
    validate_scene_color_mode(cli_override, ColorMode::Spectral);
    document = spectral;
    document["integrator"]["color_mode"] = "xyz";
    rejects([&] { (void)load(); }, "/integrator/color_mode");
    for (const auto &invalid :
         {Json{{"samples", {{600, 1}, {600, .5}}}}, Json{{"samples", {{359, 1}, {600, .5}}}},
          Json{{"samples", {{420, -1}, {600, .5}}}}, Json{{"samples", {{420, 1.1}, {600, .5}}}}}) {
        document = spectral;
        document["surfaces"][0]["color"] = invalid;
        rejects([&] { (void)load(); }, "/surfaces");
    }
    document = spectral;
    document["surfaces"][4]["k"] = {1, 2, 3};
    rejects([&] { (void)load(); }, "/surfaces");
    document = spectral;
    document["surfaces"][3]["abbe_number"] = 0;
    rejects([&] { (void)load(); }, "abbe_number");
    document = spectral;
    document["instances"][0].update({{"surface", "glass"}, {"interior", nullptr}, {"exterior", nullptr}});
    rejects([&] { (void)load(); }, "boundary");

    document = base;
    document.erase("environment_medium");
    document["media"] =
        Json::array({{{"id", "fog"}, {"type", "homogeneous"}, {"sigma_a", {.1, 0, 0}}, {"sigma_s", {0, 0, 0}}}});
    validate_scene_color_mode(load(), ColorMode::Spectral); // Unused declarations are allowed.
    document["camera"]["medium"] = "fog";
    auto medium_scene = load();
    validate_scene_color_mode(medium_scene, ColorMode::Spectral);
    validate_scene_color_mode(medium_scene, ColorMode::Rgb);
    medium_scene.camera.medium_index.reset();
    medium_scene.volumes.push_back({.medium_index = 0});
    validate_scene_color_mode(medium_scene, ColorMode::Spectral);
    medium_scene.volumes.clear();
    medium_scene.instances[0].medium_interface = MediumInterface{0u, ~0u};
    validate_scene_color_mode(medium_scene, ColorMode::Spectral);
    medium_scene.media[0].kind = MediumKind::Grid;
    rejects_mode(medium_scene, ColorMode::Spectral, "missing density grid in medium 'fog'");

    document["media"][0]["sigma_a"] = spectrum;
    document["media"][0]["sigma_s"] = spectrum;
    document["media"][0]["emission"] = spectrum;
    medium_scene = load();
    check(medium_scene.media[0].sigma_a_spectrum && medium_scene.media[0].sigma_s_spectrum &&
              medium_scene.media[0].emission_spectrum,
          "native homogeneous coefficients and source retain their curves");
    validate_scene_color_mode(medium_scene, ColorMode::Spectral);
    rejects_mode(medium_scene, ColorMode::Rgb, "medium 'fog'/sigma_a requires spectral color mode");
    document["media"][0]["sigma_a"] = Json{{"samples", {{500, 1}, {500, 2}}}};
    rejects([&] { (void)load(); }, "/media/sigma_a/samples");

    document["media"][0] = {{"id", "fog"}, {"type", "homogeneous"}, {"material", "mist"}, {"emission", spectrum}};
    document["volume_materials"] =
        Json::array({{{"id", "mist"}, {"extinction", spectrum}, {"albedo", spectrum},
                      {"phase", {{"type", "dual_hg"}, {"g1", .2}, {"g2", -.4}, {"weight", .8}}}}});
    medium_scene = load();
    const auto &mist = *medium_scene.media[0].material;
    check(mist.extinction_spectrum && mist.albedo_spectrum && mist.phase->kind == PhaseKind::DualHg,
          "native volume material retains both spectra and its constant phase");
    validate_scene_color_mode(medium_scene, ColorMode::Spectral);
    rejects_mode(medium_scene, ColorMode::Rgb, "volume material 'mist'/extinction requires spectral color mode");
    document["volume_materials"][0]["albedo"]["samples"][0][1] = 1.1;
    rejects([&] { (void)load(); }, "/volume_materials/mist/albedo");
}
void test_volumes(const std::filesystem::path &temp) {
    Json document{
        {"format", "sowilo.scene"},
        {"integrator", {{"type", "path"}}},
        {"camera", {{"type", "pinhole"}, {"origin", {0, 0, -1}}, {"target", {0, 0, 1}}}},
        {"media",
         Json::array({{{"id", "fog"}, {"type", "homogeneous"}, {"sigma_a", {.1, .2, .3}}, {"sigma_s", {.4, .5, .6}}}})},
        {"volumes", Json::array({{{"id", "region"}, {"medium", "fog"}, {"min", {-1, -1, 0}}, {"max", {1, 1, 2}}}})}};
    const auto path = temp / "volumes.json";
    auto load = [&] {
        write_text(path, document.dump());
        return load_scene(path);
    };
    const auto parsed = load();
    check(parsed.instances.empty() && parsed.media.size() == 1 && parsed.volumes.size() == 1,
          "pure volume scene parsed");
    check(parsed.media[0].g == 0 && parsed.media[0].density_scale == 1, "medium defaults");
    const auto clean = document;
    document["meters_per_unit"] = .01;
    document["volumes"][0]["scale"] = {2, 3, 4};
    const auto units = load();
    check(near(units.volumes[0].object_to_world(2, 2), .04f) && near(units.media[0].sigma_a[0], .1f),
          "volume positions convert to metres while coefficients remain inverse metres");
    document = clean;
    document["media"][0]["sigma_a"] = {-1, 0, 0};
    rejects([&] { (void)load(); }, "nonnegative");
    document = clean;
    document["media"][0]["g"] = 1;
    rejects([&] { (void)load(); }, "strictly between");
    try {
        (void)load();
    } catch (const SceneError &error) {
        const std::string message = error.what();
        check(message.find("volumes.json/media/g") != std::string::npos,
              "medium validation lost the scene path and field");
    }
    document = clean;
    document["volumes"][0]["medium"] = "missing";
    rejects([&] { (void)load(); }, "unknown reference");
    document = clean;
    document["volumes"][0]["max"] = {-1, 1, 2};
    rejects([&] { (void)load(); }, "positive extent");
    document = clean;
    document["environment_medium"] = "fog";
    rejects([&] { (void)load(); }, "unbounded media");
    document = clean;
    document["volumes"][0]["scale"] = {1, 0, 1};
    rejects([&] { (void)load(); }, "invertible");
    document = clean;
    document["media"].push_back(document["media"][0]);
    rejects([&] { (void)load(); }, "duplicate");
    document = clean;
    document["media"][0]["emission"] = {.1, .2, .3};
    check(near(load().media[0].emission[1], .2f), "homogeneous emission parsed");
    document["media"][0]["emission"] = {-1, 0, 0};
    rejects([&] { (void)load(); }, "nonnegative");
}
void test_volume_materials(const std::filesystem::path &temp) {
    Json document{
        {"format", "sowilo.scene"},
        {"integrator", {{"type", "path"}}},
        {"camera", {{"type", "pinhole"}, {"origin", {0, 0, -1}}, {"target", {0, 0, 1}}}},
        {"volume_fields",
         Json::array({{{"id", "albedo"},
                       {"type", "color_ramp"},
                       {"input", "mapped"},
                       {"points", Json::array({{{"position", 0}, {"value", {.1, .3, .5}}},
                                               {{"position", 1}, {"value", {.9, .7, .6}}}})}},
                      {{"id", "mapped"}, {"type", "remap"}, {"input", "seed"}, {"scale", -2}, {"offset", .75}},
                      {{"id", "phase"},
                       {"type", "scalar_ramp"},
                       {"input", "seed"},
                       {"points", Json::array({{{"position", 0}, {"value", -.5}}, {{"position", .5}, {"value", .5}}})}},
                      {{"id", "rgb"}, {"type", "rgb"}, {"r", "seed"}, {"g", .5}, {"b", .75}},
                      {{"id", "seed"}, {"type", "constant"}, {"value", .25}},
                      {{"id", "signed"}, {"type", "constant"}, {"value", -2}}})},
        {"volume_materials",
         Json::array({{{"id", "smoke"}, {"extinction", {.4, .6, .8}}, {"albedo", "albedo"}, {"anisotropy", "phase"}},
                      {{"id", "defaults"}, {"extinction", {1, 2, 3}}}})},
        {"media", Json::array({{{"id", "fog"}, {"type", "homogeneous"}, {"material", "smoke"}, {"ior", 1.1}},
                               {{"id", "fog-copy"}, {"type", "homogeneous"}, {"material", "smoke"}}})},
        {"volumes", Json::array({{{"id", "region"}, {"medium", "fog"}, {"min", {-1, -1, 0}}, {"max", {1, 1, 2}}}})}};
    const auto path = temp / "volume-materials.json";
    auto load = [&] {
        write_text(path, document.dump());
        return load_scene(path);
    };
    auto parsed = load();
    check(parsed.volume_fields.size() == 6 && parsed.volume_materials.size() == 2,
          "named volume fields/materials inventory");
    check(parsed.media[0].material == parsed.volume_materials[0] &&
              parsed.media[1].material == parsed.media[0].material,
          "media share immutable volume material");
    check(near(parsed.media[0].material->extinction, {.4f, .6f, .8f}) && near(parsed.media[0].ior, 1.1f),
          "material extinction and medium IOR");
    check(near(parsed.volume_fields[1]->lower, {.25f, .25f, .25f}) &&
              near(parsed.volume_fields[1]->upper, {.25f, .25f, .25f}),
          "forward scalar references and negative affine remap");
    check(near(parsed.volume_fields[0]->lower, {.3f, .4f, .525f}) &&
              near(parsed.volume_fields[0]->upper, {.3f, .4f, .525f}),
          "color ramp range propagation");
    check(near(parsed.volume_fields[2]->lower[0], 0.f) && near(parsed.volume_fields[3]->lower, {.25f, .5f, .75f}),
          "scalar ramp and scalar RGB composition");
    check(near(parsed.volume_materials[1]->albedo->constant_value(), {1, 1, 1}) &&
              parsed.volume_materials[1]->anisotropy->constant_value()[0] == 0.f,
          "new material defaults white albedo and isotropic phase");
    const Json clean = document;
    document["meters_per_unit"] = .01;
    document["media"][0]["translate"] = {100, 200, 300};
    document["volumes"][0]["translate"] = {400, 500, 600};
    const auto placed = load();
    check(placed.boundary_regions.size() == 2 && placed.boundary_regions[0].medium_index == 0 &&
              placed.boundary_regions[0].boundary_medium &&
              near(placed.boundary_regions[0].object_to_world(0, 3), 1.f) &&
              near(placed.volumes[0].object_to_world(0, 3), 4.f),
          "boundary medium placement and additive volume placement must remain independent");
    check(placed.media[0].material == placed.media[1].material,
          "placement must not duplicate a shared local medium material");
    document = clean;

    auto rejects_at = [&](std::string_view diagnostic) {
        try {
            (void)load();
        } catch (const SceneError &error) {
            const auto expected = utf8_path(path) + std::string(diagnostic);
            check(error.what() == expected, "expected exact diagnostic '" + expected + "', got: " + error.what());
            return;
        }
        throw std::runtime_error("expected scene field rejection");
    };
    for (const auto key : {"scale", "offset"}) {
        document["volume_fields"][1][key] = "invalid";
        rejects_at(std::string{"/volume_fields/mapped/"} + key + ": expected finite number");
        document = clean;
    }
    auto bad = [&](std::string_view expected) {
        rejects([&] { (void)load(); }, expected);
        document = clean;
    };
    document["media"][0]["sigma_s"] = {0, 0, 0};
    bad("cannot combine");
    document["media"][0]["material"] = "missing";
    bad("unknown reference");
    document["volume_materials"][0]["albedo"] = "missing";
    bad("unknown reference");
    document["volume_materials"][0]["albedo"] = "seed";
    bad("RGB");
    document["volume_materials"][0]["anisotropy"] = "albedo";
    bad("scalar");
    document["volume_materials"][0]["albedo"] = {1.01, 0, 0};
    bad("[0,1]");
    document["volume_materials"][0]["anisotropy"] = -1;
    bad("strictly between");
    document["volume_materials"][0]["extinction"] = {-1, 0, 0};
    bad("nonnegative");
    document["volume_materials"][0].erase("extinction");
    bad("required property");
    document["volume_fields"][1]["input"] = "albedo";
    bad("cycle");
    document["volume_fields"][1]["input"] = "missing";
    bad("unknown reference");
    document["volume_fields"].push_back(document["volume_fields"][0]);
    bad("duplicate id");
    document["volume_materials"].push_back(document["volume_materials"][0]);
    bad("duplicate id");
    document["volume_fields"][0]["points"][1]["position"] = 0;
    bad("ramp");
    document["volume_fields"][3]["r"] = "albedo";
    bad("scalar");
    document["volume_fields"][5]["type"] = "noise";
    bad("unsupported volume field");
    document["volume_fields"][5]["value"] = 1e100;
    bad("finite float range");

    // A legacy scene keeps its original coefficient bits without conversion
    // through sigma_t and albedo, including signed-zero coefficient channels.
    document.erase("volume_materials");
    document.erase("volume_fields");
    document["media"] = Json::array({{{"id", "fog"},
                                      {"type", "homogeneous"},
                                      {"sigma_a", {.1, .3, -0.0}},
                                      {"sigma_s", {.7, .2, 0.0}},
                                      {"g", .33}}});
    const auto legacy = load().media[0];
    check(!legacy.material && std::bit_cast<std::uint32_t>(legacy.sigma_a[0]) == std::bit_cast<std::uint32_t>(.1f) &&
              std::bit_cast<std::uint32_t>(legacy.sigma_a[2]) == std::bit_cast<std::uint32_t>(-0.f) &&
              std::bit_cast<std::uint32_t>(legacy.sigma_s[0]) == std::bit_cast<std::uint32_t>(.7f),
          "legacy constant coefficient bits preserved");

    nanovdb::tools::build::FloatGrid source(.2f, "attribute");
    source.getAccessor().setValue({0, 0, 0}, -.4f);
    source.getAccessor().setValue({1, 0, 0}, .8f);
    source.tree().root().addTile<1>({32, 0, 0}, -.3f, false);
    source.setTransform(.5, nanovdb::Vec3d(4, 5, 6));
    nanovdb::io::writeGrid((temp / "attribute.nvdb").string(), nanovdb::tools::createNanoGrid(source));
    nanovdb::tools::build::FloatGrid density(0.f, "density");
    density.getAccessor().setValue({0, 0, 0}, 2.f);
    nanovdb::io::writeGrid((temp / "density.nvdb").string(), nanovdb::tools::createNanoGrid(density));

    document = clean;
    document["meters_per_unit"] = .01;
    document["volume_fields"] = Json::array(
        {{{"id", "property"},
          {"type", "grid"},
          {"filename", "attribute.nvdb"},
          {"grid", "attribute"},
          {"translate", {1, 2, 3}},
          {"scale", {2, 3, 4}}},
         {{"id", "other-placement"},
          {"type", "grid"},
          {"filename", "attribute.nvdb"},
          {"grid", "attribute"},
          {"translate", {8, 9, 10}}},
         {{"id", "color"},
          {"type", "color_ramp"},
          {"input", "property"},
          {"points",
           Json::array({{{"position", -.4}, {"value", {0, .2, 1}}}, {{"position", .8}, {"value", {1, .8, .1}}}})}},
         {{"id", "density-property"}, {"type", "grid"}, {"filename", "density.nvdb"}},
         {{"id", "density-albedo"},
          {"type", "color_ramp"},
          {"input", "density-property"},
          {"points",
           Json::array({{{"position", 0}, {"value", {.2, .4, .6}}}, {{"position", 2}, {"value", {.8, .7, .3}}}})}}});
    document["volume_materials"][0]["albedo"] = "color";
    document["volume_materials"][0]["anisotropy"] = "property";
    document["media"][0] = {{"id", "fog"}, {"type", "grid"}, {"material", "smoke"}, {"filename", "density.nvdb"}};
    document["volumes"][0].erase("min");
    document["volumes"][0].erase("max");
    parsed = load();
    check(near(parsed.volume_fields[0]->lower[0], -.4f) && near(parsed.volume_fields[0]->upper[0], .8f),
          "general attribute importer retains signed values and nonzero background");
    const auto &first = parsed.volume_fields[0]->binding;
    const auto &second = parsed.volume_fields[1]->binding;
    check(first.asset == second.asset && near(first.asset->background, .2f) &&
              near(first.asset->index_to_object(0, 0), .5f) && near(first.asset->index_to_object(0, 3), 4.f),
          "field bindings share native grid asset and its original transform");
    check(near(first.field_to_material(0, 0), 2.f) && near(first.field_to_material(0, 3), 1.f) &&
              near(second.field_to_material(0, 3), 8.f),
          "field placements remain independent and apply source unit conversion once at region");
    const auto &density_asset = *parsed.media[0].grid;
    check(density_asset.range_max == 2.f && density_asset.maximum() >= density_asset.range_max &&
              near(density_asset.maximum(), 2.f) && parsed.media[0].material->anisotropy == parsed.volume_fields[0],
          "independent density and property assets");
    check(parsed.volume_fields[3]->binding.asset == std::static_pointer_cast<const FieldAsset>(parsed.media[0].grid),
          "density and attribute roles share one immutable file/grid asset");
    check(near(parsed.volumes[0].object_to_world(0, 0), .01f), "field placement does not alter region world units");
    document["volume_materials"][0]["albedo"] = "property";
    rejects([&] { (void)load(); }, "RGB");
    document["volume_materials"][0]["albedo"] = "color";
    document["volume_fields"][0]["scale"] = "invalid";
    rejects_at("/volume_fields/property/scale: expected array of 3 numbers");
    document["volume_fields"][0]["scale"] = {0, 1, 1};
    rejects([&] { (void)load(); }, "invertible");
    document["volume_fields"][0]["scale"] = {2, 3, 4};
    document["volume_fields"][0]["grid"] = "missing";
    rejects([&] { (void)load(); }, "missing");
    document["volume_fields"][0]["grid"] = "attribute";
    document["volume_materials"][0]["albedo"] = "density-albedo";
    document["media"][0]["emission"] = {1, 1, 1};
    document["media"][0]["emission_grid"] = "density";
    document["media"][0]["temperature_grid"] = "density";
    document["media"][0]["temperature_scale"] = 1500;
    parsed = load();
    check(parsed.media[0].grid == parsed.media[0].emission_grid &&
              parsed.media[0].grid == parsed.media[0].temperature_grid &&
              parsed.volume_fields[3]->binding.asset ==
                  std::static_pointer_cast<const FieldAsset>(parsed.media[0].grid),
          "density/emission/temperature/property roles share canonical asset");
    parsed.media[0].temperature_grid.reset();
    validate_scene_color_mode(parsed, ColorMode::Spectral);
    {
        auto conflict = parsed;
        auto material = std::make_shared<MediumMaterial>(*parsed.media[0].material);
        material->albedo_spectrum = SpectralCurve{{{360.f, .5f}, {830.f, .5f}}};
        conflict.media[0].material = std::move(material);
        try {
            validate_scene_color_mode(conflict, ColorMode::Spectral);
            throw std::runtime_error("spectral mode accepted two volume albedo inputs");
        } catch (const std::invalid_argument &error) {
            check(std::string_view(error.what()).contains("conflicts with a spatial RGB albedo"),
                  "spectral mode reports conflicting native and spatial albedo inputs");
        }
    }
    document["media"][0] = {{"id", "fog"},
                            {"type", "homogeneous"},
                            {"material", "smoke"},
                            {"filename", "density.nvdb"},
                            {"temperature_grid", "density"},
                            {"temperature_scale", 1500}};
    document["volumes"][0]["min"] = {-1, -1, 0};
    document["volumes"][0]["max"] = {1, 1, 2};
    parsed = load();
    check(!parsed.media[0].grid && parsed.media[0].temperature_grid && parsed.media[0].temperature_scale == 1500.f,
          "homogeneous material permits independent thermal field");
    check(parsed.volume_fields[3]->binding.asset ==
              std::static_pointer_cast<const FieldAsset>(parsed.media[0].temperature_grid),
          "homogeneous thermal and attribute roles share canonical asset");
    validate_scene_color_mode(parsed, ColorMode::Spectral);
    document["media"][0]["temperature_scale"] = 25000;
    const auto at_limit = load();
    validate_scene_color_mode(at_limit, ColorMode::Spectral);
    check(at_limit.media[0].temperature_grid->range_max * at_limit.media[0].temperature_scale == 50000.f,
          "authored temperature at 50000 kelvin is accepted");
    document["media"][0]["temperature_scale"] = 25001;
    rejects([&] { (void)load(); }, "50000 kelvin");
    document["media"][0]["temperature_scale"] = 1500;
    parsed.media[0].temperature_offset = std::numeric_limits<float>::max();
    parsed.media[0].temperature_scale = 2.f;
    try {
        validate_scene_color_mode(parsed, ColorMode::Spectral);
        throw std::runtime_error("spectral mode accepted an overflowing temperature transform");
    } catch (const std::invalid_argument &error) {
        check(std::string_view(error.what()).contains("temperature scaling exceeds FP32 range"),
              "spectral validation checks the scaled zero-temperature background");
    }

    // Independent coefficients are expressible with rho=1 and no density
    // asset. Both phase lobes and their mixture weight use the field schema.
    document["volume_fields"].push_back(
        {{"id", "phase-weight"}, {"type", "remap"}, {"input", "property"}, {"scale", .5}, {"offset", .2}});
    document["volume_materials"][0]["extinction"] = "color";
    document["volume_materials"][0].erase("anisotropy");
    document["volume_materials"][0]["phase"] = {
        {"type", "dual_hg"}, {"g1", "property"}, {"g2", -.3}, {"weight", "phase-weight"}};
    parsed = load();
    const auto physical = parsed.media[0].material;
    check(!parsed.media[0].grid && physical->extinction_field == parsed.volume_fields[2] &&
              material_extinction_varying(*physical),
          "independent RGB extinction does not require density");
    check(physical->phase && physical->phase->kind == PhaseKind::DualHg &&
              physical->phase->g1 == parsed.volume_fields[0] && physical->phase->weight == parsed.volume_fields[5] &&
              near(physical->phase->g2->constant_value()[0], -.3f),
          "dual HG retains two scalar lobes and a shared spatial weight");
    parsed.media[0].temperature_grid.reset();
    validate_scene_color_mode(parsed, ColorMode::Spectral);
    const auto stage_two = document;
    auto invalid_stage_two = [&](std::string_view expected) {
        rejects([&] { (void)load(); }, expected);
        document = stage_two;
    };
    document["volume_materials"][0]["extinction"] = "property";
    invalid_stage_two("RGB");
    document["volume_materials"][0]["phase"]["g1"] = 1.;
    invalid_stage_two("(-1,1)");
    document["volume_materials"][0]["phase"]["g2"] = "color";
    invalid_stage_two("scalar");
    document["volume_materials"][0]["phase"]["weight"] = "property";
    invalid_stage_two("[0,1]");
    document["volume_materials"][0]["phase"]["weight"] = 1.01;
    invalid_stage_two("[0,1]");
    document["volume_materials"][0]["phase"].erase("g2");
    invalid_stage_two("required property");
    document["volume_materials"][0]["phase"]["type"] = "unsupported";
    invalid_stage_two("hg, dual_hg or rayleigh");
    document["volume_materials"][0]["anisotropy"] = 0.;
    invalid_stage_two("cannot combine");
    document["volume_materials"][0]["phase"] = {{"type", "hg"}, {"g", "property"}};
    parsed = load();
    check(parsed.media[0].material->phase->kind == PhaseKind::Hg &&
              parsed.media[0].material->phase->g1 == parsed.volume_fields[0],
          "explicit single HG field parses");
    document["volume_fields"].push_back({{"id", "constant-extinction"}, {"type", "constant"}, {"value", {.4, .6, .8}}});
    document["volume_materials"][0]["extinction"] = "constant-extinction";
    parsed = load();
    check(!parsed.media[0].material->extinction_field && near(parsed.media[0].material->extinction, {.4f, .6f, .8f}),
          "constant extinction subgraphs collapse to the existing coefficient fast path");
    document["volume_materials"][0]["phase"] = {{"type", "rayleigh"}};
    parsed = load();
    check(parsed.media[0].material->phase->kind == PhaseKind::Rayleigh,
          "unpolarized Rayleigh phase parses without HG parameters");
    document["volume_materials"][0]["phase"]["g"] = .2;
    rejects([&] { (void)load(); }, "unsupported property");
    document["volume_materials"][0]["phase"].erase("g");
    document["volume_materials"][0]["anisotropy"] = .2;
    rejects([&] { (void)load(); }, "cannot combine");
}

void test_geometry_diagnostics(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    const auto path = temp / "geometry-diagnostics.json";
    auto &geometry = document["geometry"][0];
    const auto id = geometry["id"];
    const Json quad = {{"id", id},        {"type", "quad"},  {"p0", {0, 0, 0}},
                       {"p1", {1, 0, 0}}, {"p2", {1, 1, 0}}, {"p3", {0, 1, 0}}};
    const Json box = {{"id", id}, {"type", "box"}, {"min", {0, 0, 0}}, {"max", {1, 1, 1}}};
    auto rejects_at = [&](const std::string &diagnostic) {
        write_text(path, document.dump());
        try {
            (void)load_scene(path);
        } catch (const SceneError &error) {
            const auto expected = utf8_path(path) + "/geometry" + diagnostic;
            check(error.what() == expected, "expected exact diagnostic '" + expected + "', got: " + error.what());
            return;
        }
        throw std::runtime_error("expected geometry rejection");
    };
    for (const auto key : {"p0", "p1", "p2", "p3", "min", "max"}) {
        geometry = key[0] == 'p' ? quad : box;
        geometry[key][1] = "invalid";
        rejects_at(std::string{"/"} + key + "/1: expected finite number");
        geometry.erase(key);
        rejects_at(std::string{"/"} + key + ": required property is missing");
    }
    geometry = quad;
    geometry["p1"] = geometry["p0"];
    rejects_at(": quad: quad is degenerate or exceeds finite geometry range");
    geometry = box;
    geometry["max"] = geometry["min"];
    rejects_at(": box: box min must be smaller than max on every axis");
}

void test_medium_boundaries(const std::filesystem::path &source, const std::filesystem::path &temp) {
    auto document = read_json(source / "scenes/cornell_box/scene.json");
    document.erase("environment_medium");
    document["media"] = Json::array(
        {{{"id", "water"}, {"type", "homogeneous"}, {"sigma_a", {.1, .2, .3}}, {"sigma_s", {0, 0, 0}}, {"ior", 1.33}}});
    document["camera"]["medium"] = "water";
    document["instances"][0]["interior"] = "water";
    document["instances"][0]["exterior"] = nullptr;
    const auto path = temp / "medium-boundaries.json";
    auto load = [&] {
        write_text(path, document.dump());
        return load_scene(path);
    };
    auto parsed = load();
    check(parsed.camera.medium_index == 0u && parsed.instances[0].medium_interface->interior == 0u &&
              parsed.instances[0].medium_interface->exterior == ~0u && near(parsed.media[0].ior, 1.33f),
          "medium interface references and IOR");
    const auto clean = document;
    document["camera"]["medium"] = "missing";
    rejects([&] { (void)load(); }, "unknown reference");
    document = clean;
    document["instances"][0].erase("exterior");
    rejects([&] { (void)load(); }, "exterior");
    document = clean;
    document["media"][0]["ior"] = 0;
    rejects([&] { (void)load(); }, "IOR");
    document = clean;
    document["surfaces"].push_back({{"id", "boundary"}, {"type", "interface"}});
    document["instances"][0]["surface"] = "boundary";
    rejects([&] { (void)load(); }, "matching medium IORs");
    document["media"][0]["ior"] = 1;
    check(load().materials.back().kind == MaterialKind::Interface, "null interface surface parsed");
    document["instances"][0].erase("interior");
    document["instances"][0].erase("exterior");
    rejects([&] { (void)load(); }, "requires interior/exterior");
}
void test_principled_point_media(const std::filesystem::path &temp) {
    const auto points = temp / "medium-points.bin";
    {
        std::ofstream stream(points, std::ios::binary);
        stream << "SOWPT001";
        auto write = [&](std::uint64_t value, unsigned bytes) {
            for (unsigned i = 0; i < bytes; ++i) stream.put(static_cast<char>((value >> (8 * i)) & 255));
        };
        for (int point = 0; point < 2; ++point) {
            write(0, 4);
            for (double v : {1., 0., 0., double(point * 10), 0., 1., 0., 0., 0., 0., 1., 0.})
                write(std::bit_cast<std::uint64_t>(v), 8);
        }
        check(bool(stream), "write point medium fixture");
    }
    Json document = Json::parse(R"({"format":"sowilo.scene", "meters_per_unit":0.01,
      "integrator":{"type":"path"}, "camera":{"type":"pinhole","origin":[0,0,3],"target":[0,0,0]},
      "surfaces":[{"id":"glass","type":"principled","specular_transmission":1,"ior":1.5}],
      "media":[{"id":"inside","type":"homogeneous","ior":1.5,"sigma_a":[1,2,3],"sigma_s":[0,0,0]}],
      "geometry":[{"id":"patch","type":"quad","p0":[0,0,0],"p1":[1,0,0],"p2":[1,1,0],"p3":[0,1,0]}],
      "instances":[{"id":"ordinary","geometry":"patch","surface":"glass","interior":"inside","exterior":null}],
      "point_instance_batches":[{"filename":"medium-points.bin","prototypes":[[
        {"geometry":"patch","surface":"glass","interior":"inside","exterior":null}]]}]})");
    const auto path = temp / "point-medium-scene.json";
    auto load = [&] { write_text(path, document.dump()); return load_scene(path); };
    document["light_link_groups"] = {"area", "rim"};
    document["instances"][0]["light_links"] = {"area"};
    document["point_instance_batches"][0]["light_links"] = {"rim"};
    document["point_instance_batches"][0]["prototypes"][0][0]["light_links"] = {"area"};
    document["area_emitters"] = Json::array({{{"id", "source"}, {"type", "area"}, {"radiance", {1, 2, 3}}, {"light_link", "rim"}}});
    const auto scene = load();
    check(scene.instances.size() == 3, "all ordinary and point medium boundaries retained");
    check(scene.instances[0].light_link_mask == 1u && scene.instances[1].light_link_mask == 3u &&
          scene.instances[2].light_link_mask == 3u && scene.emitters[0].light_link_mask == 2u,
          "ordinary and point parts retain light-link membership");
    for (const auto &instance : scene.instances)
        check(instance.medium_interface && instance.medium_interface->interior == 0u &&
              instance.medium_interface->exterior == ~0u, "point parts share source absorption medium");
    check(near(scene.instances[2].object_to_world(0, 3), .1f) &&
          near(scene.instances[2].object_to_world(0, 0), .01f), "point medium units applied once");
    const auto valid = document;
    document["instances"][0]["light_links"] = {"missing"};
    rejects(load, "missing");
    document = valid;
    document["light_link_groups"] = Json::array();
    for (unsigned i = 0; i != 33; ++i) document["light_link_groups"].push_back(std::to_string(i));
    rejects(load, "at most 32");
    document = valid;
    document["point_instance_batches"][0]["camera_visible"] = false;
    rejects(load, "camera-invisible medium boundaries");
    document = valid;
    document["instances"][0]["camera_visible"] = false;
    document["instances"][0].erase("interior");
    document["instances"][0].erase("exterior");
    check(!load().instances[0].camera_visible, "camera visibility follows the authored instance");
    document = valid;
    auto &surface = document["surfaces"][0];
    surface["thin"] = true;
    document["instances"][0].erase("interior");
    document["instances"][0].erase("exterior");
    document.erase("point_instance_batches");
    document["textures"] = Json::array({{{"id", "level"}, {"type", "constant"},
                                          {"value_type", "float"}, {"value", .375}}});
    for (const auto key : principled_scalar_names) surface[std::string(key) + "_texture"] = "level";
    surface["bump_texture"] = "level";
    surface["bump_space"] = "object";
    const auto mapped = load();
    const auto &m = mapped.materials[0];
    check(m.principled.thin && m.bump_object_space, "thin surface and object bump parsed");
    for (auto ref : m.principled_textures) check(ref && ref->index == 0, "principled texture reference");
    surface["bump_space"] = "tangent";
    rejects(load, "bump_space");
    surface["bump_space"] = "world";
    surface.erase("bump_texture");
    rejects(load, "bump_texture");
    surface.erase("bump_space");
    for (const auto key : principled_scalar_names) surface.erase(std::string(key) + "_texture");
    surface["diffuse_transmission_texture"] = "level";
    document["textures"][0]["value"] = 2.;
    (void)load();
    document["textures"][0]["value"] = 2.1;
    rejects(load, "principled texture");
    document = valid;
    document["instances"] = Json::array();
    document["surfaces"][0]["thin"] = true;
    rejects(load, "thin surface cannot define medium boundaries");
    document = valid;
    document["instances"] = Json::array();
    document["point_instance_batches"][0]["prototypes"][0][0].erase("exterior");
    rejects(load, "exterior");
    document = valid;
    document["instances"] = Json::array();
    document["textures"] = Json::array({{{"id", "cutout"}, {"type", "constant"}, {"value_type", "float"}, {"value", .5}}});
    document["surfaces"][0]["alpha_texture"] = "cutout";
    rejects(load, "medium boundary cannot have cutout coverage");
}

void test_curve_stream(const std::filesystem::path &temp) {
    const auto path = temp / "controls.sowcv";
    const auto write = [&](bool oriented, float width, unsigned count) {
        std::ofstream stream(path, std::ios::binary);
        stream.write("SOWCV001", 8);
        auto integer = [&](std::uint32_t value) {
            for (unsigned i = 0; i < 4; ++i) stream.put(static_cast<char>(value >> (8 * i)));
        };
        auto number = [&](float value) { integer(std::bit_cast<std::uint32_t>(value)); };
        for (auto value : {2u, 9u, unsigned(oriented), 4u, count}) integer(value);
        for (unsigned i = 0; i < 9; ++i) {
            number(i < 4 ? 0.f : 1.f);
            number(float(i));
            number(0.f);
            number(i == 4 ? width : .5f);
        }
        if (oriented)
            for (unsigned i = 0; i < 9; ++i)
                for (float value : {0.f, 0.f, 1.f}) number(value);
    };
    write_text(temp / "curves.json", R"({"format":"sowilo.scene","integrator":{"type":"path"},
        "camera":{"type":"pinhole","origin":[0,0,3],"target":[0,0,0]},
        "surfaces":[{"id":"mat","type":"matte"}],
        "geometry":[{"id":"strand","type":"bspline_curves","filename":"controls.sowcv"}],
        "instances":[{"id":"hair","geometry":"strand","surface":"mat"}]})");
    auto load = [&] { return load_scene(temp / "curves.json"); };
    for (bool oriented : {false, true}) {
        write(oriented, .75f, 5);
        const auto scene = load();
        const auto &mesh = scene.meshes.at(0);
        check(mesh.curve_spans == std::vector<std::uint32_t>{0, 4, 5}, "no spans across separate strands");
        check(mesh.curve_normals.size() == (oriented ? 9u : 0u), "preserve ribbon orientation");
        check(near(mesh.curve_controls.at(4)[3], .375f), "convert authored diameter to radius once");
    }
    write(false, -1.f, 5);
    rejects(load, "invalid curve control or width");
    write(false, .5f, 6);
    rejects(load, "invalid control count");
    write_text(path, "SOWCV001");
    rejects(load, "truncated curve asset");
}

void test_point_instance_batches(const std::filesystem::path &source, const std::filesystem::path &temp) {
    Json document = read_json(source / "scenes/cornell_box/scene.json");
    document["meters_per_unit"] = .01;
    document["instances"] = Json::array();
    document["point_instance_batches"] = Json::array(
        {{{"filename", "placements.sowpt"},
          {"matrix", {1, 0, 0, 100, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}},
          {"prototypes",
           Json::array({Json::array({{{"geometry", document["geometry"][0]["id"]},
                                      {"surface", document["surfaces"][0]["id"]},
                                      {"matrix", {1, 0, 0, 10, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}}})})}}});
    const auto fixture = temp / "placements.sowpt";
    const auto write = [&](std::uint32_t slot, double x, bool masked) {
        std::ofstream stream(fixture, std::ios::binary);
        stream.write("SOWPT001", 8);
        const auto integer = [&](std::uint64_t value, unsigned bytes) {
            for (unsigned i = 0; i < bytes; ++i) stream.put(static_cast<char>(value >> (8 * i)));
        };
        const auto record = [&](std::uint32_t prototype) {
            integer(prototype, 4);
            for (double value : {1., 0., 0., x, 0., 1., 0., 0., 0., 0., 1., 0.})
                integer(std::bit_cast<std::uint64_t>(value), 8);
        };
        record(slot);
        if (masked) record(std::numeric_limits<std::uint32_t>::max());
    };
    const auto load = [&] {
        write_text(temp / "points.json", document.dump());
        return load_scene(temp / "points.json");
    };
    write(0, 2., true);
    const auto scene = load();
    check(scene.instances.size() == 1 && scene.meshes.size() == 8, "masked points retain shared source geometry");
    check(near(scene.instances[0].object_to_world(0, 3), 1.12f),
          "compose parent, point and part before unit conversion");
    write(1, 2., false);
    rejects([&] { (void)load(); }, "unknown prototype slot");
    write(0, std::numeric_limits<double>::quiet_NaN(), false);
    rejects([&] { (void)load(); }, "non-finite transform");
    write_text(fixture, "SOWPT001x");
    rejects([&] { (void)load(); }, "invalid point-instance stream length");
}

} // namespace

int main() {
    try {
        TemporaryDirectory temp;
        test_scene_contracts(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_principled_point_media(temp.path);
        test_curve_stream(temp.path);
        test_point_instance_batches(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_json_structure(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_camera(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_film(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_scene_render(temp.path);
        test_sppm_scene(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_spectral_scene(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_volumes(temp.path);
        test_volume_materials(temp.path);
        test_geometry_diagnostics(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_medium_boundaries(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_assets(temp.path);
        test_weighted_normals(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_image_texture(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_uv_mapping(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_reflectance_formats(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_delta_surfaces(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_diffuse_transmission(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_layered_materials(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_general_layer_stacks(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        test_alpha_textures(std::filesystem::path{SOWILO_SOURCE_DIR}, temp.path);
        std::cout << "Scene contracts passed: " << checks << " checks\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Scene test failed: " << error.what() << '\n';
        return 1;
    }
}
