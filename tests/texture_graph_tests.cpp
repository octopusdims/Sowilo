#include "scene/build_materials.hpp"
#include "texture/upload_images.hpp"
#include "texture/upload_batch.hpp"
#include "texture/prepare_images.hpp"
#include "texture/adopt_image.hpp"
#include "scene/scene.hpp"
#include "surface/material_resources.hpp"
#include "test_device.hpp"
#include "assets/image_loader.hpp"
#include "mip_reference.hpp"
#include <nlohmann/json.hpp>
#include <stb_image_write.h>
#include <barrier>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
using Json = nlohmann::json;
unsigned checks{};
void check(bool condition, const std::string &message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
void near(float actual, float expected, const char *message) {
    check(std::isfinite(actual) && std::abs(actual - expected) < 2e-5f,
          std::string{message} + ": " + std::to_string(actual) + " != " + std::to_string(expected));
}
template <class F> void rejects(F &&f, const char *text) {
    try {
        f();
    } catch (const std::exception &e) {
        check(std::string{e.what()}.find(text) != std::string::npos, std::string{"wrong diagnostic: "} + e.what());
        return;
    }
    throw std::runtime_error(std::string{"expected rejection: "} + text);
}
struct TemporaryDirectory {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("sowilo-texture-graph-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryDirectory() { std::filesystem::create_directories(path); }
    ~TemporaryDirectory() {
        std::error_code e;
        std::filesystem::remove_all(path, e);
    }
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
    const unsigned char gray[] = {128, 128, 128};
    const auto png_path = temp.path / "data.png";
    check(stbi_write_png(png_path.string().c_str(), 1, 1, 3, gray, 3) != 0, "write scalar PNG fixture");
    const unsigned char rgba[] = {64, 128, 192, 96};
    check(stbi_write_png((temp.path / "rgb.png").string().c_str(), 1, 1, 4, rgba, 4) != 0, "write RGB average fixture");
    near(adopt_image(load_image_file(png_path), false).pixel(0)[0], 128.f / 255.f, "linear PNG keeps data values");
    near(adopt_image(load_image_file(png_path), true).pixel(0)[0], .2158605f, "color PNG decodes sRGB");
    write_scene(path, original);
    auto scene = load_scene(path);
    check(scene.textures.size() == 15, "all typed graph nodes loaded");
    check(scene.images.size() == 4 && scene.images[1].shared_pixels == 0u && scene.images[2].shared_pixels == 0u,
          "same linear image shares decoded pixels despite different channel and UV transform");
    auto table = upload_scene_materials(device, scene);
    check(has_feature(table.features, MaterialFeature::TextureGraph), "graph feature enabled");
    check(has_feature(table.features, MaterialFeature::SurfaceMapping), "mapping feature enabled");
    check(scene.materials[8].normal_texture && scene.materials[9].bump_texture, "mapping roots loaded");
    check(require(table.textures.images.pixels.download()).size() == 3,
          "shared image uploaded once with its mip chain");
    auto output = device.create_buffer<float4>(scene.materials.size());
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        Var<sowilo::Surface> surface;
        surface.uv.store(float2{.25f, .5f});
        surface.footprint_u.store(0.f);
        surface.footprint_v.store(0.f);
        if_(dispatch_id().x == 10u, [&] { surface.uv.store(float2{.5f, .5f}); });
        const auto m = sowilo::dsl::material_parameters(table, dispatch_id().x, surface.load());
        out.write(dispatch_id().x, sowilo::dsl::pack(m.color, m.alpha));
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
    auto srgb = [](double byte) {
        const auto v = byte / 255.;
        return v <= .04045 ? v / 12.92 : std::pow((v + .055) / 1.055, 2.4);
    };
    near(values[12][3], float((srgb(64) + srgb(128) + srgb(192)) / 3), "decode RGB before averaging, excluding alpha");
    near(values[13][3], 0.f, "sqrt preserves exact smooth roughness");

    auto bad = [&](auto change, const char *message) {
        auto value = original;
        change(value);
        write_scene(path, value);
        rejects([&] { (void)load_scene(path); }, message);
    };
    bad([](Json &v) { v["textures"][0]["a"] = "squared"; }, "cycle");
    bad([](Json &v) { v["textures"][0]["a"] = "absent"; }, "unknown reference");
    bad([](Json &v) { v["textures"][0]["value_type"] = "float"; }, "float scale requires");
    bad([](Json &v) { v["textures"][11]["input"] = "imported-rough"; }, "cycle");
    bad([](Json &v) { v["textures"][11]["input"] = "tint"; }, "sqrt requires a float");
    bad([](Json &v) { v["textures"][11]["value_type"] = "color"; }, "sqrt requires a float");
    bad(
        [](Json &v) {
            v["textures"][11]["input"] = "half";
            v["textures"][5]["value"] = 4;
        },
        "texture root must stay in [0,1]");
    bad([](Json &v) { v["surfaces"][0]["roughness_texture"] = "base"; }, "requires a float");
    bad([](Json &v) { v["surfaces"][0]["color_texture"] = "rough"; }, "requires a color");
    bad([](Json &v) { v["surfaces"][8]["normal_texture"] = "rough"; }, "requires a color");
    bad([](Json &v) { v["surfaces"][9]["bump_texture"] = "base"; }, "requires a float");
    bad([](Json &v) { v["surfaces"][8]["bump_texture"] = "rough"; }, "choose either");
    bad([](Json &v) { v["textures"][9]["value"] = {2, 2, 2}; }, "texture root must stay in [0,1]");
    bad(
        [](Json &v) {
            std::string child = "quarter";
            for (unsigned i = 0; i < 64; ++i) {
                const auto id = "deep-" + std::to_string(i);
                v["textures"].push_back(
                    {{"id", id}, {"type", "scale"}, {"value_type", "float"}, {"a", child}, {"b", "quarter"}});
                child = id;
            }
            v["surfaces"][0]["roughness_texture"] = child;
        },
        "more than 64");
    for (float ior : {1.f, 1.5f}) {
        auto v = original;
        v["surfaces"][0]["type"] = "coateddiffuse";
        v["surfaces"][0]["ior"] = ior;
        v["surfaces"][0]["roughness_texture"] = "zero";
        write_scene(path, v);
        const auto smooth = load_scene(path);
        check(smooth.materials[0].kind == MaterialKind::CoatedDiffuse, "smooth coating texture is accepted");
        (void)upload_scene_materials(device, smooth);
        v["surfaces"][0].erase("roughness_texture");
        v["surfaces"][0]["roughness"] = .01;
        write_scene(path, v);
        check(load_scene(path).materials[0].roughness == .01f, "small positive coating roughness is accepted");
    }
    scene.textures[2].value = {2, 2, 2};
    rejects([&] { (void)upload_scene_materials(device, scene); }, "texture root must stay in [0,1]");
    scene.textures[2].value = {.8f, .8f, .8f};
    scene.materials[0].kind = MaterialKind::CoatedDiffuse;
    scene.materials[0].roughness_texture = FloatTextureRef{8};
    (void)upload_scene_materials(device, scene);
    scene.materials[0].kind = MaterialKind::Plastic;
    scene.materials[0].roughness_texture = FloatTextureRef{4};
    scene.textures[0].first = 999;
    rejects([&] { (void)upload_scene_materials(device, scene); }, "child index");

    HostScene deep;
    deep.textures.push_back({.name = "base", .value_type = TextureValue::Float, .value = {.5f, .5f, .5f}});
    for (std::uint32_t i = 1; i < 65; ++i)
        deep.textures.push_back({.name = "scale",
                                 .value_type = TextureValue::Float,
                                 .operation = TextureOperation::Scale,
                                 .first = i - 1,
                                 .second = 0});
    (void)texture_topology(deep.textures, 0, 0);
    rejects([&] { (void)texture_program(deep.textures, 64); }, "more than 64");
    // A shared child appears once, before all users, even with forward indices.
    const std::vector<TextureNode> diamond{
        {.name = "root", .operation = TextureOperation::Scale, .first = 1, .second = 2},
        {.name = "left", .operation = TextureOperation::Scale, .first = 3, .second = 3},
        {.name = "right", .operation = TextureOperation::Scale, .first = 3, .second = 1},
        {.name = "constant", .value = {.5f, .5f, .5f}}};
    (void)texture_topology(diamond, 0, 0);
    check(texture_program(diamond, 0) == std::vector<std::uint32_t>{3, 1, 2, 0},
          "root traversal must deduplicate shared children and preserve dependency order");
}
void packed_images(Device &device) {
    std::vector<ImageTexture> packed, floating;
    for (unsigned kind = 0; kind < 3; ++kind) {
        ImageTexture a, b;
        a.name = "packed";
        b.name = "floating";
        a.image.width = b.image.width = 7;
        a.image.height = b.image.height = 5;
        a.srgb = kind == 0;
        a.packed_alpha = kind != 2;
        for (unsigned p = 0; p < 35; ++p) {
            const unsigned r = (p * 37) & 255u, g = (p * 71 + 9) & 255u, blue = (p * 19 + 127) & 255u,
                           alpha = (p * 13 + 31) & 255u;
            a.rgba8.push_back(r | (g << 8u) | (blue << 16u) | (alpha << 24u));
            b.image.pixels.push_back(a.pixel(p));
            if (a.packed_alpha) b.alpha.push_back(a.coverage(p));
        }
        packed.push_back(std::move(a));
        floating.push_back(std::move(b));
    }
    ImageTexture view;
    view.name = "view";
    view.shared_pixels = 0u;
    view.uv_scale = {-2, 3};
    view.uv_offset = {.1f, -.3f};
    packed.push_back(view);
    floating.push_back(view);
    packed.push_back(floating[1]);
    floating.push_back(floating[1]); // Mixed encodings use distinct atlas offsets.
    // Tiny banks force texels, rows and mip levels to cross resource boundaries.
    const auto encoded = upload_images(device, packed, 16, nullptr,
                                       {.batch_bytes = 64, .max_in_flight = 2, .transient_bytes = 4u << 20});
    const auto reference = upload_images(device, floating);
    check(encoded.info.state()->is_immutable() && encoded.levels.state()->is_immutable() &&
              encoded.transforms.state()->is_immutable() && encoded.srgb.state()->is_immutable(),
          "image metadata must be published as immutable resources");
    check(!encoded.pixels.state()->is_immutable() && encoded.pixels.state()->immutable_words().empty(),
          "read-only pixel access must not imply immutable content facts");
    for (const auto &bank : encoded.packed)
        check(!bank.state()->is_immutable() && bank.state()->immutable_words().empty(),
              "asynchronously uploaded pixel banks must not carry immutable content facts");
    const auto serial =
        upload_images(device, packed, 16, nullptr,
                      {.batch_bytes = 64, .max_in_flight = 2, .transient_bytes = 4u << 20, .preparation_tasks = 1});
    check(require(serial.info.download()) == require(encoded.info.download()), "parallel image view layout changed");
    check(require(serial.levels.download()) == require(encoded.levels.download()), "parallel mip layout changed");
    check(require(serial.pixels.download()) == require(encoded.pixels.download()), "parallel float atlas changed");
    for (unsigned i = 0; i < serial.packed.size(); ++i)
        check(require(serial.packed[i].download()) == require(encoded.packed[i].download()),
              "parallel packed atlas changed");
    check(encoded.pixels.size() == 42 && encoded.packed.size() == 8,
          "only the float image uses float storage; packed rows cross banks");
    const auto info = require(encoded.info.download());
    check(info[0][2] == info[3][2], "packed texture views share every mip level");
    const auto levels = require(encoded.levels.download());
    std::vector<unsigned> bytes;
    for (const auto &bank : encoded.packed) {
        const auto chunk = require(bank.download());
        bytes.insert(bytes.end(), chunk.begin(), chunk.end());
    }
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned p = 0; p < 35; ++p)
            check(bytes[levels[info[i][2]][2] + p] == packed[i].rgba8[p], "source PNG texels remain byte-exact");
    for (unsigned i = 0; i < 3; ++i) {
        RgbaPixels base{7, 5, {}};
        for (unsigned p = 0; p < 35; ++p) {
            const auto v = floating[i].pixel(p);
            base.pixels.insert(base.pixels.end(), {v[0], v[1], v[2], floating[i].coverage(p)});
        }
        const auto chain = build_mip_chain(std::move(base));
        for (unsigned mip = 1; mip < chain.size(); ++mip) {
            const auto offset = levels[info[i][2] + mip][2];
            for (std::size_t p = 0; p < chain[mip].pixels.size() / 4; ++p) {
                const auto *v = chain[mip].pixels.data() + p * 4;
                const auto expected = encode_byte(v[0], packed[i].srgb) | (encode_byte(v[1], packed[i].srgb) << 8) |
                                      (encode_byte(v[2], packed[i].srgb) << 16) | (encode_byte(v[3], false) << 24);
                check(bytes[offset + p] == expected, "uploaded mip differs from full-chain reference bytes");
            }
        }
    }
    std::vector<float4> queries;
    for (unsigned image = 0; image < 3; ++image)
        for (unsigned p = 0; p < 35; ++p)
            queries.push_back({float(image), (p % 7 + .5f) / 7.f, 1.f - (p / 7 + .5f) / 5.f, 0.f});
    for (unsigned image = 0; image < 5; ++image)
        for (float footprint : {.2f, .5f, 1.f, 4.f}) queries.push_back({float(image), -.375f, 1.825f, footprint});
    const auto input = require(device.create_buffer<float4>(queries));
    auto output = device.create_buffer<float4>(queries.size() * 2);
    Kernel1D kernel = [&](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto q = in.read(i);
        const auto uv = make_float2(extract<1>(q), extract<2>(q));
        const auto index = cast<std::uint32_t>(extract<0>(q));
        const auto fp = extract<3>(q);
        out.write(i * 2u, sowilo::dsl::image_sample(encoded, index, uv, fp, fp));
        out.write(i * 2u + 1u, sowilo::dsl::image_sample(reference, index, uv, fp, fp));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(queries.size()), 32u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned i = 0; i < queries.size(); ++i)
        for (unsigned c = 0; c < 4; ++c) {
            const auto tolerance = queries[i][3] == 0 ? 3e-6f : c == 3 ? .002f : .0045f;
            check(std::abs(actual[2 * i][c] - actual[2 * i + 1][c]) <= tolerance,
                  "packed filtering differs from linear reference beyond storage quantization");
        }
    TemporaryDirectory temp;
    const auto png_path = temp.path / "rgba.png";
    const unsigned char rgba[]{10, 20, 30, 40, 128, 64, 255, 190};
    check(stbi_write_png(png_path.string().c_str(), 2, 1, 4, rgba, 8) != 0, "write packed PNG fixture");
    const auto packed_file = load_image_file(png_path);
    check(packed_file.pixels.empty() && packed_file.alpha.empty() && packed_file.rgba8.size() == 8 &&
              packed_file.source_has_alpha,
          "asset loader keeps PNG channels packed, including alpha");
    const auto decoded = adopt_image(packed_file, true);
    check(decoded.float_pixels().empty() && decoded.alpha_pixels().empty() && decoded.packed_pixels().size() == 2 &&
              decoded.has_alpha(),
          "reflectance image keeps the packed PNG asset");
    for (unsigned i = 0; i < 2; ++i)
        check(decoded.packed_pixels()[i] == (unsigned(rgba[i * 4]) | unsigned(rgba[i * 4 + 1]) << 8u |
                                             unsigned(rgba[i * 4 + 2]) << 16u | unsigned(rgba[i * 4 + 3]) << 24u),
              "PNG decoder preserves channel bytes");
    for (bool srgb : {false, true})
        for (bool alpha : {false, true}) {
            auto shared = decoded;
            shared.srgb = srgb;
            shared.packed_alpha = alpha;
            ImageTexture raw;
            raw.image.width = 2;
            raw.image.height = 1;
            raw.srgb = srgb;
            raw.packed_alpha = alpha;
            raw.rgba8.assign(decoded.packed_pixels().begin(), decoded.packed_pixels().end());
            const auto a = image_statistics(shared), b = image_statistics(raw);
            check(a.lower[0] == b.lower[0] && a.lower[1] == b.lower[1] && a.lower[2] == b.lower[2] &&
                      a.upper[0] == b.upper[0] && a.upper[1] == b.upper[1] && a.upper[2] == b.upper[2] &&
                      a.alpha_lower == b.alpha_lower && a.alpha_upper == b.alpha_upper,
                  "immutable byte extrema must match the pixel scan for every encoding");
        }
    auto invalid = decoded;
    invalid.image.width = 1;
    rejects([&] { (void)upload_images(device, {invalid}); }, "dimensions");
    invalid = decoded;
    invalid.image.pixels.push_back({1, 1, 1});
    rejects([&] { (void)upload_images(device, {invalid}); }, "immutable and mutable");
    ImageTexture editable;
    editable.image = {1, 1, {{.2f, .4f, .6f}}};
    (void)upload_images(device, {editable});
    editable.image.pixels[0][0] = 2.f;
    (void)upload_images(device, {editable});
    check(image_statistics(editable).upper[0] == 2.f, "mutable HDR range is rescanned");
    editable.image.pixels[0][0] = -1.f;
    rejects([&] { (void)upload_images(device, {editable}); }, "nonnegative");
    StartupMetrics metrics;
    (void)upload_images(device, {decoded}, 1u << 27, &metrics);
    const auto measured = metrics.snapshot();
    check(measured.counts.at("image_statistics_reused") == 1 && !measured.counts.contains("image_statistics_scanned"),
          "file asset statistics must be reused");
    ImageTexture forward_view;
    forward_view.shared_pixels = 1;
    const auto forward = upload_images(device, {forward_view, decoded});
    const auto forward_info = require(forward.info.download());
    check(forward_info[0] == forward_info[1], "forward pixel-owner reference changed the atlas layout");
    rejects([&] { (void)upload_images(device, {decoded}, 16, nullptr, {.preparation_tasks = 0}); }, "one or two tasks");
    // A huge user budget must fail arithmetic validation before attempting any
    // allocation of a batch whose command/staging/retirement copies overflow.
    rejects(
        [&] {
            constexpr auto maximum = std::numeric_limits<std::size_t>::max();
            (void)upload_images(device, {decoded}, 16, nullptr,
                                {.batch_bytes = (maximum / 4) & ~std::size_t{3}, .transient_bytes = maximum});
        },
        "budget");
}
void metadata_budget(Device &device) {
    // Sharing a single texel does not eliminate per-view immutable metadata.
    // Its canonical, command and staging copies must fit before any upload.
    std::vector<ImageTexture> many_views(8192);
    many_views[0].image = {1, 1, {{.2f, .4f, .6f}}};
    for (std::size_t i = 1; i < many_views.size(); ++i) many_views[i].shared_pixels = 0;
    rejects(
        [&] { (void)upload_images(device, many_views, 16, nullptr, {.batch_bytes = 64, .transient_bytes = 3u << 20}); },
        "budget");
    StartupMetrics metrics;
    const auto views =
        upload_images(device, many_views, 16, &metrics, {.batch_bytes = 64, .transient_bytes = 4u << 20});
    check(views.info.size() == many_views.size() && views.pixels.size() == 1,
          "metadata budgeting changed shared image storage");
    check(metrics.snapshot().counts.at("texture_preparation_peak_bytes") <= (4u << 20),
          "immutable metadata publication exceeded the preparation budget");
}
void upload_batches(Device &device) {
    StartupMetrics metrics;
    auto a = device.create_buffer<std::uint32_t>(48), b = device.create_buffer<std::uint32_t>(9);
    TextureUploadBatch batch{device, &metrics, {.batch_bytes = 1024, .max_in_flight = 2, .transient_bytes = 4096}};
    for (unsigned i = 0; i < 16; ++i) {
        std::array<std::uint32_t, 3> values{i * 3, i * 3 + 1, i * 3 + 2};
        batch.append(a, values, i * 3);
        values.fill(999); // Both coalescing and recorded commands own their input.
    }
    std::array<std::uint32_t, 9> other{11, 22, 33, 44, 55, 66, 77, 88, 99};
    batch.append(b, other);
    batch.finish();
    batch.finish();
    auto actual = require(a.download());
    for (unsigned i = 0; i < actual.size(); ++i) check(actual[i] == i, "coalesced upload lost source data");
    check(require(b.download()) == std::vector<std::uint32_t>(other.begin(), other.end()),
          "bank switch lost upload data");
    const auto coalesced = metrics.snapshot().counts;
    check(coalesced.at("texture_upload_submissions") == 1 && coalesced.at("texture_upload_commands") == 2,
          "adjacent small intervals must coalesce while different buffers share a submission");
    check(coalesced.at("texture_upload_bytes") == (48 + 9) * 4, "upload byte accounting");
    rejects([&] { batch.append(b, other); }, "finished");
    {
        StartupMetrics empty_metrics;
        TextureUploadBatch empty{
            device, &empty_metrics, {.batch_bytes = 64, .max_in_flight = 2, .transient_bytes = 256, .max_commands = 1}};
        const std::array<std::uint32_t, 1> value{17};
        empty.append(a, value);
        empty.upload(b, std::span<const std::uint32_t>{});
        empty.append(b, value);
        empty.finish();
        check(empty_metrics.snapshot().counts.at("texture_upload_submissions") == 2,
              "empty upload must not let a batch exceed the copy command limit");
    }

    for (auto working : {std::size_t{0}, std::size_t{64}}) {
        StartupMetrics bounded;
        auto target = device.create_buffer<std::uint32_t>(97);
        TextureUploadBatch chunks{device, &bounded, {.batch_bytes = 32, .max_in_flight = 2, .transient_bytes = 128}};
        chunks.working_set(working);
        std::vector<std::uint32_t> values(97);
        for (unsigned i = 0; i < values.size(); ++i) values[i] = i * 17;
        chunks.append(target, values);
        const std::array<std::uint32_t, 7> replacement{9, 8, 7, 6, 5, 4, 3};
        chunks.append(target, replacement);
        chunks.finish();
        std::copy(replacement.begin(), replacement.end(), values.begin());
        check(require(target.download()) == values, "batched uploads must preserve offset, tail and overwrite order");
        const auto counts = bounded.snapshot().counts;
        check(counts.at("texture_upload_submissions") == 13, "large uploads must split at the batch budget");
        check(counts.at("texture_upload_in_flight_peak") <= (working ? 1 : 2), "in-flight batch bound exceeded");
        check(counts.at("texture_upload_transient_peak_bytes") <= (working ? 64 : 128),
              "command/staging budget exceeded");
        check(counts.at("texture_preparation_peak_bytes") <= 128, "mip working set was not budgeted");
    }
    StartupMetrics commands;
    auto target = device.create_buffer<std::uint32_t>(8);
    {
        TextureUploadBatch capped{
            device, &commands, {.batch_bytes = 64, .max_in_flight = 2, .transient_bytes = 256, .max_commands = 2}};
        for (unsigned i = 0; i < 8; ++i) {
            const std::uint32_t value = i;
            capped.append(target, std::span{&value, 1}, 7 - i);
        }
        capped.finish();
    }
    check(commands.snapshot().counts.at("texture_upload_submissions") == 4,
          "nonadjacent command count must also be bounded");
    auto reversed = require(target.download());
    for (unsigned i = 0; i < 8; ++i) check(reversed[i] == 7 - i, "nonadjacent upload order changed");
    {
        TextureUploadBatch interrupted{device, nullptr, {.batch_bytes = 16, .max_in_flight = 2, .transient_bytes = 64}};
        interrupted.append(target, reversed);
        rejects([&] { interrupted.append(target, other); }, "out of bounds");
        // Destructor drains already submitted work after a preparation failure.
    }
    check(require(target.download()) == reversed, "failed preparation released in-flight resources early");
    rejects([&] { TextureUploadBatch bad{device, nullptr, {.batch_bytes = 0}}; }, "budget");
    rejects([&] { TextureUploadBatch bad{device, nullptr, {.batch_bytes = 64, .transient_bytes = 64}}; }, "budget");
    rejects(
        [&] {
            TextureUploadBatch bad{device, nullptr, {.batch_bytes = 32, .transient_bytes = 128}};
            bad.working_set(65);
        },
        "budget");
}
void preparation_queue() {
    using sowilo::detail::ImagePreparationQueue;
    using sowilo::detail::ImagePreparationJob;
    using sowilo::detail::ImageUploadChunk;
    const std::array<ImagePreparationJob, 2> jobs{{{.owner = 0, .workspace = 16}, {.owner = 1, .workspace = 16}}};
    auto prepare = [](const ImagePreparationJob &job, auto emit) {
        for (unsigned i = 0; i < 20; ++i) {
            ImageUploadChunk chunk{.offset = job.owner * 20 + i,
                                   .size = 1,
                                   .capacity = 1,
                                   .is_packed = true,
                                   .packed = std::make_unique<std::uint32_t[]>(1)};
            chunk.packed[0] = chunk.offset;
            emit(std::move(chunk));
        }
    };
    StartupMetrics metrics;
    std::array<unsigned, 40> output{};
    ImagePreparationQueue queue(16, 4);
    queue.run(
        jobs, 2, prepare, [&](const ImageUploadChunk &chunk) { output[chunk.offset] = chunk.packed[0]; }, &metrics);
    for (unsigned i = 0; i < output.size(); ++i) check(output[i] == i, "queue lost chunk ownership or data");
    const auto counts = metrics.snapshot().counts;
    check(counts.at("texture_preparation_tasks_peak") == 1,
          "workspace admission must serialize jobs that cannot coexist");
    check(counts.at("texture_mip_working_peak_bytes") == 16, "workspace reservation exceeded");
    check(counts.at("texture_preparation_queue_peak_bytes") == 4, "consumer-held chunk escaped queue accounting");
    StartupMetrics parallel_metrics;
    ImagePreparationQueue parallel(32, 4);
    std::barrier admitted(2);
    output.fill(0);
    parallel.run(
        jobs, 2,
        [&](const ImagePreparationJob &job, auto emit) {
            admitted.arrive_and_wait();
            prepare(job, emit);
        },
        [&](const ImageUploadChunk &chunk) { output[chunk.offset] = chunk.packed[0]; }, &parallel_metrics);
    for (unsigned i = 0; i < output.size(); ++i) check(output[i] == i, "concurrent producers lost chunk data");
    const auto parallel_counts = parallel_metrics.snapshot().counts;
    check(parallel_counts.at("texture_preparation_tasks_peak") == 2,
          "workspace budget must admit both producers when they fit");
    check(parallel_counts.at("texture_mip_working_peak_bytes") == 32, "concurrent workspace accounting changed");
    check(parallel_counts.at("texture_preparation_queue_peak_bytes") == 4,
          "concurrent producers exceeded queue budget");
    rejects(
        [&] {
            ImagePreparationQueue too_small(15, 4);
            too_small.run(jobs, 2, prepare, [](const auto &) {}, nullptr);
        },
        "workspace");
    rejects(
        [&] {
            ImagePreparationQueue too_small(16, 3);
            too_small.run(jobs, 2, prepare, [](const auto &) {}, nullptr);
        },
        "chunk exceeds queue budget");
    rejects(
        [&] {
            ImagePreparationQueue failed(16, 4);
            failed.run(
                jobs, 2, [](const auto &, auto) { throw std::runtime_error("producer fault"); }, [](const auto &) {},
                nullptr);
        },
        "producer fault");
    rejects(
        [&] {
            ImagePreparationQueue failed(16, 4);
            failed.run(jobs, 2, prepare, [](const auto &) { throw std::runtime_error("consumer fault"); }, nullptr);
        },
        "consumer fault");
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        run(device);
        packed_images(device);
        metadata_budget(device);
        upload_batches(device);
        preparation_queue();
        std::cout << checks << " texture graph checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
