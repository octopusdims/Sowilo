#include "surface/gpu_materials.hpp"
#include "test_device.hpp"
#include "texture/image_loader.hpp"
#include <nlohmann/json.hpp>
#include <stb_image_write.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
using Json = nlohmann::json;
namespace gpu = sowilo::gpu;
unsigned checks{};
void check(bool condition, const std::string &message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
void near(float actual, float expected, const char *message) {
    check(std::isfinite(actual) && std::abs(actual - expected) < 2e-5f,
          std::string{message} + ": " + std::to_string(actual) + " != " + std::to_string(expected));
}
template<class F> void rejects(F &&f, const char *text) {
    try { f(); }
    catch (const std::exception &e) {
        check(std::string{e.what()}.find(text) != std::string::npos, std::string{"wrong diagnostic: "} + e.what());
        return;
    }
    throw std::runtime_error(std::string{"expected rejection: "} + text);
}
struct TemporaryDirectory {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("sowilo-texture-graph-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryDirectory() { std::filesystem::create_directories(path); }
    ~TemporaryDirectory() { std::error_code e; std::filesystem::remove_all(path, e); }
};
Json document() {
    return Json::parse(R"({
      "format":"sowilo.scene","integrator":{"type":"path"},
      "camera":{"type":"pinhole","origin":[0,0,3],"target":[0,0,0]},
      "textures":[
        {"id":"squared","type":"scale","value_type":"color","a":"scaled","b":"scaled"},
        {"id":"scaled","type":"scale","value_type":"color","a":"base","b":"gain"},
        {"id":"gain","type":"constant","value_type":"float","value":0.8},
        {"id":"base","type":"image","filename":"pixels.pfm","coordinates":{"type":"uv_mapping"}},
        {"id":"rough","type":"image","value_type":"float","channel":"g","filename":"pixels.pfm",
         "coordinates":{"type":"uv_mapping","offset":[0.5,0]}},
        {"id":"half","type":"constant","value_type":"float","value":0.5},
        {"id":"quarter","type":"constant","value_type":"float","value":0.25},
        {"id":"metal-rough","type":"scale","value_type":"float","a":"half","b":"quarter"},
        {"id":"zero","type":"constant","value_type":"float","value":0},
        {"id":"tint","type":"constant","value_type":"color","value":[0.2,0.4,0.6]},
        {"id":"scalar-checker","type":"checker","value_type":"float",
         "even":{"type":"constant","value_type":"float","value":0.2},
         "odd":{"type":"constant","value_type":"float","value":0.6},
         "coordinates":{"type":"uv_mapping"}},
        {"id":"imported-rough","type":"sqrt","value_type":"float","input":"rough"},
        {"id":"average","type":"image","value_type":"float","channel":"average","filename":"pixels.pfm",
         "coordinates":{"type":"uv_mapping"}},
        {"id":"average-srgb","type":"image","value_type":"float","channel":"average","filename":"rgb.png",
         "encoding":"srgb","coordinates":{"type":"uv_mapping"}},
        {"id":"smooth-sqrt","type":"sqrt","value_type":"float","input":"zero"}
      ],
      "surfaces":[
        {"id":"plastic","type":"plastic","color_texture":"squared","roughness_texture":"rough"},
        {"id":"metal","type":"conductor","eta":[1,1,1],"k":[2,2,2],"roughness_texture":"metal-rough","remap_roughness":false},
        {"id":"mirror","type":"conductor","eta":[1,1,1],"k":[2,2,2],"roughness_texture":"zero"},
        {"id":"matte","type":"matte","color_texture":"tint"},
        {"id":"checker-roughness","type":"plastic","roughness_texture":"scalar-checker"},
        {"id":"rough-glass","type":"dielectric","roughness_texture":"rough"},
        {"id":"smooth-glass","type":"dielectric","roughness_texture":"zero"},
        {"id":"frosted-glass","type":"dielectric","roughness":0.25,"remap_roughness":false},
        {"id":"normal-mapped","type":"matte","normal_texture":"tint"},
        {"id":"bump-mapped","type":"matte","bump_texture":"rough"},
        {"id":"imported","type":"coateddiffuse","roughness_texture":"imported-rough","remap_roughness":false},
        {"id":"averaged","type":"dielectric","roughness_texture":"average","remap_roughness":false},
        {"id":"averaged-srgb","type":"dielectric","roughness_texture":"average-srgb","remap_roughness":false},
        {"id":"smooth-imported","type":"coateddiffuse","roughness_texture":"smooth-sqrt","remap_roughness":false}
      ],
      "geometry":[{"id":"quad","type":"quad","p0":[0,0,0],"p1":[1,0,0],"p2":[1,1,0],"p3":[0,1,0]}],
      "instances":[{"id":"object","geometry":"quad","surface":"plastic"}]
    })");
}
void write_scene(const std::filesystem::path &path, const Json &value) { std::ofstream(path) << value.dump(); }

void run(Device &device) {
    TemporaryDirectory temp;
    const auto path = temp.path / "scene.json";
    {
        std::ofstream pfm(temp.path / "pixels.pfm", std::ios::binary);
        pfm << "PF\n2 1\n-1\n";
        for (float v : {.25f, .5f, .75f, .5f, .75f, 1.f}) pfm.write(reinterpret_cast<const char *>(&v), sizeof(v));
    }
    const auto original = document();
    const unsigned char gray[] = {128,128,128};
    const auto png_path = temp.path / "data.png";
    check(stbi_write_png(png_path.string().c_str(), 1, 1, 3, gray, 3) != 0, "write scalar PNG fixture");
    const unsigned char rgba[] = {64,128,192,96};
    check(stbi_write_png((temp.path/"rgb.png").string().c_str(),1,1,4,rgba,4) != 0,"write RGB average fixture");
    near(load_reflectance_image(png_path, false).image.pixels[0].x, 128.f/255.f, "linear PNG keeps data values");
    near(load_reflectance_image(png_path).image.pixels[0].x, .2158605f, "color PNG decodes sRGB");
    write_scene(path, original);
    auto scene = load_scene(path);
    check(scene.textures.size() == 15, "all typed graph nodes loaded");
    check(scene.images.size() == 4 && scene.images[1].shared_pixels == 0u && scene.images[2].shared_pixels == 0u,
          "same linear image shares decoded pixels despite different channel and UV transform");
    auto table = upload_materials(device, scene);
    check(has_feature(table.features, SceneFeature::TextureGraph), "graph feature enabled");
    check(has_feature(table.features, SceneFeature::SurfaceMapping), "mapping feature enabled");
    check(scene.materials[8].normal_texture && scene.materials[9].bump_texture, "mapping roots loaded");
    check(require(table.images.pixels.download()).size() == 3, "shared image uploaded once with its mip chain");
    auto output = device.create_buffer<float4>(scene.materials.size());
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        gpu::Surface surface;
        surface.uv = float2{.25f, .5f}; surface.footprint_u = 0.f; surface.footprint_v = 0.f;
        if_(dispatch_id().x == 10u,[&] { surface.uv = float2{.5f,.5f}; });
        const auto m = gpu::material_parameters(table, dispatch_id().x, surface);
        out.write(dispatch_id().x, gpu::pack(m.color, m.alpha));
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), static_cast<unsigned>(scene.materials.size()), 32u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    near(values[0][0], .04f, "forward-referenced DAG red");
    near(values[0][1], .16f, "forward-referenced DAG green");
    near(values[0][2], .36f, "forward-referenced DAG blue");
    near(values[0][3], .5625f, "scalar image channel and independent mapping feed remapped roughness");
    near(values[1][3], .125f, "scalar scale feeds unremapped metal alpha");
    near(values[2][3], 0.f, "zero texture retains smooth conductor limit");
    near(values[3][2], .6f, "constant color root");
    near(values[4][3], .04f, "scalar checker feeds spatial roughness");
    near(values[5][3], .5625f, "dielectric scalar roughness texture is remapped");
    near(values[6][3], 0.f, "zero roughness texture retains smooth dielectric limit");
    near(values[7][3], .25f, "dielectric constant alpha is preserved");
    near(values[10][3], std::sqrt(.625f), "sqrt is evaluated after image filtering for imported roughness");
    near(values[11][3], .5f, "arithmetic RGB average is distinct from luminance and red");
    auto srgb = [](double byte) { const auto v = byte/255.; return v <= .04045 ? v/12.92 : std::pow((v+.055)/1.055,2.4); };
    near(values[12][3], float((srgb(64)+srgb(128)+srgb(192))/3), "decode RGB before averaging, excluding alpha");
    near(values[13][3], 0.f, "sqrt preserves exact smooth roughness");

    auto bad = [&](auto change, const char *message) {
        auto value = original; change(value); write_scene(path, value);
        rejects([&] { (void)load_scene(path); }, message);
    };
    bad([](Json &v) { v["textures"][0]["a"] = "squared"; }, "cycle");
    bad([](Json &v) { v["textures"][0]["a"] = "absent"; }, "unknown reference");
    bad([](Json &v) { v["textures"][0]["value_type"] = "float"; }, "float scale requires");
    bad([](Json &v) { v["textures"][11]["input"] = "imported-rough"; }, "cycle");
    bad([](Json &v) { v["textures"][11]["input"] = "tint"; }, "sqrt requires a float");
    bad([](Json &v) { v["textures"][11]["value_type"] = "color"; }, "sqrt requires a float");
    bad([](Json &v) { v["textures"][11]["input"] = "half"; v["textures"][5]["value"] = 4; }, "texture root must stay in [0,1]");
    bad([](Json &v) { v["surfaces"][0]["roughness_texture"] = "base"; }, "requires a float");
    bad([](Json &v) { v["surfaces"][0]["color_texture"] = "rough"; }, "requires a color");
    bad([](Json &v) { v["surfaces"][8]["normal_texture"] = "rough"; }, "requires a color");
    bad([](Json &v) { v["surfaces"][9]["bump_texture"] = "base"; }, "requires a float");
    bad([](Json &v) { v["surfaces"][8]["bump_texture"] = "rough"; }, "choose either");
    bad([](Json &v) { v["textures"][9]["value"] = {2, 2, 2}; }, "texture root must stay in [0,1]");
    bad([](Json &v) {
        std::string child = "quarter";
        for (unsigned i = 0; i < 64; ++i) {
            const auto id = "deep-" + std::to_string(i);
            v["textures"].push_back({{"id", id}, {"type", "scale"}, {"value_type", "float"}, {"a", child}, {"b", "quarter"}});
            child = id;
        }
        v["surfaces"][0]["roughness_texture"] = child;
    }, "more than 64");
    for (float ior : {1.f,1.5f}) {
        auto v = original;
        v["surfaces"][0]["type"] = "coateddiffuse";
        v["surfaces"][0]["ior"] = ior;
        v["surfaces"][0]["roughness_texture"] = "zero";
        write_scene(path, v);
        const auto smooth = load_scene(path);
        check(smooth.materials[0].kind == MaterialKind::CoatedDiffuse,"smooth coating texture is accepted");
        (void)upload_materials(device,smooth);
        v["surfaces"][0].erase("roughness_texture"); v["surfaces"][0]["roughness"] = .01;
        write_scene(path,v);
        check(load_scene(path).materials[0].roughness == .01f,"small positive coating roughness is accepted");
    }
    scene.textures[2].value = {2, 2, 2};
    rejects([&] { (void)upload_materials(device, scene); }, "texture root must stay in [0,1]");
    scene.textures[2].value = {.8f, .8f, .8f};
    scene.materials[0].kind = MaterialKind::CoatedDiffuse;
    scene.materials[0].roughness_texture = FloatTextureRef{8};
    (void)upload_materials(device,scene);
    scene.materials[0].kind = MaterialKind::Plastic;
    scene.materials[0].roughness_texture = FloatTextureRef{4};
    scene.textures[0].first = 999;
    rejects([&] { (void)upload_materials(device, scene); }, "child index");

    HostScene deep;
    deep.textures.push_back({.name="base", .value_type=TextureValue::Float, .value={.5f,.5f,.5f}});
    for (std::uint32_t i = 1; i < 65; ++i)
        deep.textures.push_back({.name="scale", .value_type=TextureValue::Float,
            .operation=TextureOperation::Scale, .first=i-1, .second=0});
    const auto topology = texture_topology(deep.textures, 0, 0);
    rejects([&] { (void)texture_program(deep.textures, topology, 64); }, "more than 64");
}
void packed_images(Device &device) {
    std::vector<ImageTexture> packed, floating;
    for (unsigned kind = 0; kind < 3; ++kind) {
        ImageTexture a, b;
        a.name = "packed"; b.name = "floating";
        a.image.width = b.image.width = 7; a.image.height = b.image.height = 5;
        a.srgb = kind == 0; a.packed_alpha = kind != 2;
        for (unsigned p = 0; p < 35; ++p) {
            const unsigned r = (p*37) & 255u, g = (p*71+9) & 255u, blue = (p*19+127) & 255u, alpha = (p*13+31) & 255u;
            a.rgba8.push_back(r | (g<<8u) | (blue<<16u) | (alpha<<24u));
            b.image.pixels.push_back(a.pixel(p));
            if (a.packed_alpha) b.alpha.push_back(a.coverage(p));
        }
        packed.push_back(std::move(a)); floating.push_back(std::move(b));
    }
    ImageTexture view; view.name = "view"; view.shared_pixels = 0u;
    view.uv_scale = {-2,3}; view.uv_offset = {.1f,-.3f};
    packed.push_back(view); floating.push_back(view);
    packed.push_back(floating[1]); floating.push_back(floating[1]); // Mixed encodings use distinct atlas offsets.
    // Tiny banks force texels, rows and mip levels to cross resource boundaries.
    const auto encoded = upload_images(device, packed, 16);
    const auto reference = upload_images(device, floating);
    check(encoded.pixels.size() == 42 && encoded.packed.size() == 8, "only the float image uses float storage; packed rows cross banks");
    const auto info = require(encoded.info.download());
    check(info[0][2] == info[3][2], "packed texture views share every mip level");
    const auto levels = require(encoded.levels.download());
    std::vector<unsigned> bytes;
    for (const auto &bank : encoded.packed) {
        const auto chunk = require(bank.download()); bytes.insert(bytes.end(), chunk.begin(), chunk.end());
    }
    for (unsigned i = 0; i < 3; ++i) for (unsigned p = 0; p < 35; ++p)
        check(bytes[levels[info[i][2]][2]+p] == packed[i].rgba8[p], "source PNG texels remain byte-exact");
    std::vector<float4> queries;
    for (unsigned image = 0; image < 3; ++image) for (unsigned p = 0; p < 35; ++p)
        queries.push_back({float(image), (p%7+.5f)/7.f, 1.f-(p/7+.5f)/5.f, 0.f});
    for (unsigned image = 0; image < 5; ++image)
        for (float footprint : {.2f,.5f,1.f,4.f})
            queries.push_back({float(image), -.375f, 1.825f, footprint});
    const auto input = require(device.create_buffer<float4>(queries));
    auto output = device.create_buffer<float4>(queries.size()*2);
    Kernel1D kernel = [&](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto q = in.read(i);
        const auto uv = make_float2(extract<1>(q), extract<2>(q));
        const auto index = cast<std::uint32_t>(extract<0>(q));
        const auto fp = extract<3>(q);
        out.write(i*2u, gpu::image_sample(encoded, index, uv, fp, fp));
        out.write(i*2u+1u, gpu::image_sample(reference, index, uv, fp, fp));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input,output), static_cast<unsigned>(queries.size()), 32u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned i = 0; i < queries.size(); ++i) for (unsigned c = 0; c < 4; ++c) {
        const auto tolerance = queries[i][3] == 0 ? 3e-6f : c == 3 ? .002f : .0045f;
        check(std::abs(actual[2*i][c]-actual[2*i+1][c]) <= tolerance,
              "packed filtering differs from linear reference beyond storage quantization");
    }
    TemporaryDirectory temp;
    const auto png_path = temp.path / "rgba.png";
    const unsigned char rgba[]{10,20,30,40, 128,64,255,190};
    check(stbi_write_png(png_path.string().c_str(), 2, 1, 4, rgba, 8) != 0, "write packed PNG fixture");
    const auto decoded = load_texture_image(png_path);
    check(decoded.image.pixels.empty() && decoded.alpha.empty() && decoded.rgba8.size() == 2 && decoded.has_alpha(),
          "asset loader keeps PNG channels packed, including alpha");
    for (unsigned i = 0; i < 2; ++i)
        check(decoded.rgba8[i] == (unsigned(rgba[i*4]) | unsigned(rgba[i*4+1])<<8u |
            unsigned(rgba[i*4+2])<<16u | unsigned(rgba[i*4+3])<<24u), "PNG decoder preserves channel bytes");
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        run(device);
        packed_images(device);
        std::cout << checks << " texture graph checks passed\n";
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
