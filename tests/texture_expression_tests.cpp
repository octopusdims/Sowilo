#include "scene/scene.hpp"
#include "texture/upload_textures.hpp"
#include "test_device.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <fstream>
#include <iostream>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
using Json = nlohmann::json;
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void expect_near(float actual, float expected) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 3e-6f)
        throw std::runtime_error("texture expression: " + std::to_string(actual) + " != " + std::to_string(expected));
}
template <class F> void rejects(F &&f, const char *message) {
    try { f(); }
    catch (const std::exception &e) {
        check(std::string(e.what()).find(message) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error("expected rejection");
}
Json document() {
    return Json::parse(R"({
      "format":"sowilo.scene","integrator":{"type":"path"},
      "camera":{"type":"pinhole","origin":[0,0,3],"target":[0,0,0]},
      "textures":[
        {"id":"raw","type":"constant","value":[0.25,0.5,0.75]},
        {"id":"gamma","type":"power","input":"raw","exponent":[2.2,2.2,2.2]},
        {"id":"encoded","type":"constant","value":[0.04045,0.5,1]},
        {"id":"linear","type":"linearize","input":"encoded"},
        {"id":"bottom","type":"constant","value":[0.1,0.2,0.3]},
        {"id":"top","type":"constant","value":[0.9,0.8,0.7]},
        {"id":"mask","type":"checker","value_type":"float",
         "even":{"type":"constant","value_type":"float","value":0.2},
         "odd":{"type":"constant","value_type":"float","value":0.8},
         "coordinates":{"type":"uv_mapping"}},
        {"id":"blend","type":"mix","a":"bottom","b":"top","weight":"mask"},
        {"id":"green","type":"channel","value_type":"float","input":"blend","channel":"g"},
        {"id":"offset","type":"constant","value_type":"float","value":-0.5},
        {"id":"height","type":"add","value_type":"float","a":"green","b":"offset"},
        {"id":"amount","type":"constant","value_type":"float","value":0.15},
        {"id":"bump","type":"scale","value_type":"float","a":"height","b":"amount"}
      ],
      "surfaces":[{"id":"material","type":"matte","color_texture":"blend","bump_texture":"bump"}],
      "geometry":[{"id":"quad","type":"quad","p0":[0,0,0],"p1":[1,0,0],"p2":[1,1,0],"p3":[0,1,0]}],
      "instances":[{"id":"object","geometry":"quad","surface":"material"}]
    })");
}
void run(Device &device, const std::filesystem::path &path) {
    auto json = document();
    auto load = [&] {
        { std::ofstream file(path); file << json.dump(); }
        return load_scene(path);
    };
    auto scene = load();
    TexturePrograms programs{{scene.textures, scene.images, scene.checkers}};
    expect_near(programs.bounds(7).lower[0], .26f);
    expect_near(programs.bounds(7).upper[0], .74f);
    expect_near(programs.bounds(12).lower[0], -.027f);
    expect_near(programs.bounds(12).upper[0], .027f);
    std::vector<TextureProgram> roots;
    for (const unsigned root : {1u, 3u, 7u, 8u, 12u})
        roots.push_back(programs.compile(root, scene.textures[root].value_type));
    const auto &mix = programs.instructions().at(roots[2].offset + roots[2].count - 1);
    check(roots[2].count == 4 && mix.third < roots[2].count - 1 &&
              programs.instructions().at(roots[2].offset + mix.third).operation == unsigned(TextureOperation::Checker),
          "mix must compile its UV checker weight as a third input");
    const auto textures = upload_textures(device, programs);
    const auto root_buffer = require(device.create_immutable_buffer<sowilo::TextureProgram>(roots));
    auto out = device.create_buffer<float3>(roots.size() * 2);
    Kernel1D kernel = [&](BufferWrite<float3> output) {
        const auto i = dispatch_id().x;
        const auto uv = sowilo::dsl::make_float2(.25f + cast<float>(i / 5u), Float{.25f});
        output.write(i, sowilo::dsl::texture_value(textures, root_buffer->read(i % 5u), uv, Float{0.f}, Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(out), unsigned(roots.size() * 2), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(out.download());
    // Published sRGB transfer endpoints and independently tabulated power-law
    // values; source color transforms occur after sampling, never on height data.
    const std::array<float3, 10> expected{{
        {.0473661427f, .2176376408f, .5310492251f}, {.00313080495f, .2140411405f, 1.f},
        {.26f, .32f, .38f}, {.32f, .32f, .32f}, {-.027f, -.027f, -.027f},
        {.0473661427f, .2176376408f, .5310492251f}, {.00313080495f, .2140411405f, 1.f},
        {.74f, .68f, .62f}, {.68f, .68f, .68f}, {.027f, .027f, .027f}}};
    for (unsigned i = 0; i < expected.size(); ++i)
        for (unsigned c = 0; c != 3; ++c) expect_near(actual[i][c], expected[i][c]);
    for (const auto root : {1u, 3u}) {
        const auto &node = scene.textures[root];
        const auto host = texture_expression(node, scene.textures[node.first].value);
        for (unsigned c = 0; c != 3; ++c) expect_near(host[c], expected[root == 1 ? 0 : 1][c]);
    }
    json["textures"][7]["weight"] = "height";
    rejects(load, "cycle");
    json = document(); json["textures"][1]["exponent"] = {0, 1, 1};
    rejects(load, "positive");
    json = document(); json["textures"][6]["even"]["value"] = -1;
    rejects(load, "nonnegative");
    json = document(); json["textures"][7]["weight"] = "amount"; json["textures"][11]["value"] = 1.1;
    rejects(load, "weight must stay");
    json = document(); json["textures"][1]["input"] = "bottom"; json["textures"][4]["value"] = {-1, 0, 1};
    rejects(load, "nonnegative input");
    json = document(); json["textures"][8]["channel"] = "alpha";
    rejects(load, "r, g or b");
    json = document(); json["surfaces"][0]["color_texture"] = "raw"; json["textures"][0]["value"] = {-1, 0, 1};
    json["textures"][1]["input"] = "top";
    rejects(load, "[0,1]");
}
} // namespace
int main(int argc, char **argv) {
    const auto path = std::filesystem::temp_directory_path() /
        ("sowilo-texture-expression-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    try {
        auto device = test::device(argc > 1 ? argv[1] : "interpreter");
        run(device, path);
        std::filesystem::remove(path);
        std::cout << "Texture color, blend and signed data expressions passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
