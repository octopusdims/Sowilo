#include "scene/build_materials.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "surface/material_resources.hpp"
#include "mip_reference.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include "test_device.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
unsigned checks = 0;
void check(bool value, const std::string &message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, const std::string &message, double relative = 5e-5, double absolute = 2e-6) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= absolute + relative * std::abs(expected),
          message + ": actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}
template <typename Function> void rejects(Function &&function, const std::string &expected) {
    try {
        function();
    } catch (const std::invalid_argument &error) {
        check(std::string{error.what()}.find(expected) != std::string::npos,
              "material diagnostic: " + std::string{error.what()});
        return;
    }
    throw std::runtime_error("invalid material accepted: " + expected);
}
HostScene materials() {
    HostScene scene;
    scene.checkers = {{"negative scale", {.1f, .2f, .3f}, {.8f, .4f, .9f}, {-4, 3}, {.35f, -1.2f}},
                      {"zero scale", {.2f, .8f, .4f}, {.6f, .1f, .7f}, {0, 5}, {1.1f, .4f}}};
    Material plain{.name = "plain", .color = {.6f, .7f, .8f}};
    scene.materials.push_back(plain);
    Material narrow{.name = "narrow",
                    .kind = MaterialKind::Plastic,
                    .color = {.3f, .5f, .8f},
                    .absorption = {.1f, .2f, .3f},
                    .thickness = 2.5f,
                    .roughness = .001f,
                    .ior = 1.7f,
                    .remap_roughness = false,
                    .checker_index = 0u};
    scene.materials.push_back(narrow);
    narrow.name = "remapped";
    narrow.remap_roughness = true;
    narrow.checker_index = 1u;
    scene.materials.push_back(narrow);
    narrow.name = "zero roughness";
    narrow.roughness = 0.f;
    narrow.checker_index.reset();
    scene.materials.push_back(narrow);
    narrow.name = "rough";
    narrow.roughness = .4f;
    scene.materials.push_back(narrow);
    return scene;
}
void host_validation(Device &device) {
    auto source = materials();
    const auto table = upload_scene_materials(device, source);
    const auto alpha = require(table.alpha_eta.download());
    near(alpha[1][0], .001, "unremapped alpha .001", 1e-6, 1e-11);
    near(alpha[2][0], .000001, "remapped alpha .000001", 1e-6, 1e-11);
    near(alpha[3][0], .000001, "roughness lower clamp occurs before squaring", 1e-6, 1e-11);
    near(alpha[4][0], .16, "ordinary remapped roughness");
    check(has_feature(table.features, MaterialFeature::Plastic) &&
              has_feature(table.features, MaterialFeature::Checkers),
          "material shader feature flags");
    source.materials = {source.materials[0]};
    source.checkers.clear();
    const auto plain = upload_scene_materials(device, source);
    check(!has_feature(plain.features, MaterialFeature::Plastic) &&
              !has_feature(plain.features, MaterialFeature::Checkers),
          "plain material feature flags");
    check(require(plain.checker_indices.download())[0] == ~0u, "no-checker sentinel");
    const auto nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    auto bad_material = [&](auto change, const char *message) {
        auto scene = materials();
        change(scene.materials[1]);
        rejects([&] { (void)upload_scene_materials(device, scene); }, message);
    };
    bad_material([](Material &m) { m.kind = static_cast<MaterialKind>(99); }, "unsupported material kind");
    bad_material([&](Material &m) { m.color[0] = nan; }, "color");
    bad_material([](Material &m) { m.color[1] = 1.01f; }, "color");
    bad_material([](Material &m) { m.color[2] = -.01f; }, "color");
    bad_material([&](Material &m) { m.roughness = nan; }, "roughness");
    bad_material([](Material &m) { m.roughness = 1.1f; }, "roughness");
    bad_material([&](Material &m) { m.ior = inf; }, "IOR");
    bad_material([](Material &m) { m.ior = 0; }, "IOR");
    bad_material([&](Material &m) { m.absorption[0] = inf; }, "absorption");
    bad_material([](Material &m) { m.absorption[2] = -1; }, "absorption");
    bad_material([&](Material &m) { m.thickness = nan; }, "thickness");
    bad_material([](Material &m) { m.thickness = -1; }, "thickness");
    bad_material([](Material &m) { m.checker_index = 2u; }, "checker index");
    rejects(
        [&] {
            auto scene = materials();
            scene.checkers.clear();
            (void)upload_scene_materials(device, scene);
        },
        "checker index");
    rejects([&] { (void)upload_scene_materials(device, HostScene{}); }, "must not be empty");
    HostScene delta;
    delta.materials.push_back(
        Material{.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    delta.materials.push_back(Material{.name = "silver",
                                       .kind = MaterialKind::Conductor,
                                       .eta = {.155f, .142f, .135f},
                                       .k = {3.602f, 4.183f, 4.439f},
                                       .roughness = 0.f});
    const auto metals = upload_scene_materials(device, delta);
    check(!has_feature(metals.features, MaterialFeature::Plastic) &&
              has_feature(metals.features, MaterialFeature::Conductor) &&
              has_feature(metals.features, MaterialFeature::Dielectric),
          "smooth conductor and dielectric flags");
    check(require(metals.kinds.download())[0] == 3u && require(metals.kinds.download())[1] == 2u,
          "device kind tags for dielectric and conductor");
    near(require(metals.alpha_eta.download())[0][1], 1.5, "dielectric IOR");
    near(require(metals.colors.download())[1][0], .155, "conductor eta packed in color");
    near(require(metals.absorption_thickness.download())[1][0], 3.602, "conductor k packed in absorption");
    auto rough_delta = delta;
    rough_delta.materials[1].roughness = .2f;
    rough_delta.materials[1].remap_roughness = false;
    near(require(upload_scene_materials(device, rough_delta).alpha_eta.download())[1][0], .2,
         "rough conductor preserves explicit alpha");
    bad_material(
        [](Material &m) {
            m.kind = MaterialKind::Dielectric;
            m.roughness = 0.f;
            m.ior = 0.f;
        },
        "IOR");
    auto bad_delta = [&](auto change, const char *message) {
        auto scene = delta;
        change(scene.materials[1]);
        rejects([&] { (void)upload_scene_materials(device, scene); }, message);
    };
    bad_delta([](Material &m) { m.eta[0] = 0.f; }, "conductor eta");
    bad_delta([](Material &m) { m.k[1] = -1.f; }, "conductor k");
    bad_delta([](Material &m) { m.checker_index = 0u; }, "conductor color textures");
    auto bad_checker = [&](auto change, const char *message) {
        auto scene = materials();
        change(scene.checkers[0]);
        rejects([&] { (void)upload_scene_materials(device, scene); }, message);
    };
    bad_checker([&](Checker &c) { c.even[0] = nan; }, "colors");
    bad_checker([](Checker &c) { c.odd[1] = 1.1f; }, "colors");
    bad_checker([&](Checker &c) { c.uv_scale[0] = inf; }, "UV scale and offset");
    bad_checker([&](Checker &c) { c.uv_offset[1] = nan; }, "UV scale and offset");
}

struct D {
    double x{}, y{}, z{};
    double operator[](unsigned i) const { return i == 0 ? x : i == 1 ? y : z; }
};
D operator+(D a, D b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D operator-(D a, D b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D operator*(D a, double b) { return {a.x * b, a.y * b, a.z * b}; }
double dot(D a, D b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D cross(D a, D b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
D norm(D a) { return a * (1. / std::sqrt(dot(a, a))); }
D point(const Mat4 &m, Vec3 p) {
    return {double(m(0, 0)) * p[0] + double(m(0, 1)) * p[1] + double(m(0, 2)) * p[2] + m(0, 3),
            double(m(1, 0)) * p[0] + double(m(1, 1)) * p[1] + double(m(1, 2)) * p[2] + m(1, 3),
            double(m(2, 0)) * p[0] + double(m(2, 1)) * p[1] + double(m(2, 2)) * p[2] + m(2, 3)};
}
float3 packed(D value) { return {float(value.x), float(value.y), float(value.z)}; }
D unpacked(float3 value) { return {value[0], value[1], value[2]}; }
struct Geometry {
    D p0, e1, e2, normal, grad_u, grad_v;
};
Geometry geometry(const Mat4 &transform) {
    const auto p0 = point(transform, {.2f, -.1f, .3f});
    const auto e1 = point(transform, {1.4f, .2f, .5f}) - p0;
    const auto e2 = point(transform, {-.3f, 1.5f, -.2f}) - p0;
    const auto a = dot(e1, e1), b = dot(e1, e2), c = dot(e2, e2), det = a * c - b * b;
    // Solve the 2x2 metric system in FP64, independently of the shader's
    // cross-product dual-basis calculation.
    auto gradient = [&](double d1, double d2) {
        return (e1 * (c * d1 - b * d2) + e2 * (a * d2 - b * d1)) * (1. / det);
    };
    return {p0, e1, e2, norm(cross(e1, e2)), gradient(1.6, -.3), gradient(-.6, 2.1)};
}
double coverage(double center, double width) {
    if (width <= 1e-7) return std::abs(std::fmod(std::floor(center), 2.));
    const auto low = center - width * .5, high = center + width * .5;
    double odd = 0;
    for (int cell = int(std::floor(low)); cell < int(std::ceil(high)); ++cell)
        if (cell % 2) odd += std::max(0., std::min(high, double(cell + 1)) - std::max(low, double(cell)));
    return odd / width;
}
void device_values(Device &device) {
    const auto source = materials();
    const auto table = upload_scene_materials(device, source);
    std::array<Mat4, 4> transforms;
    transforms.fill(runes::identity_matrix<4>());
    transforms[1] = runes::matrix_from_rows<4>({2, .3f, 0, 1, 0, 3, .2f, -2, .25f, 0, .5f, 4, 0, 0, 0, 1});
    transforms[2] = runes::matrix_from_rows<4>({-1, 0, 0, -3, 0, 2, 0, 1, 0, 0, .4f, 3, 0, 0, 0, 1});
    transforms[3] = runes::matrix_from_rows<4>({0, 0, 2, 0, 0, .5f, 0, 0, -3, 0, 0, 0, 0, 0, 0, 1});
    std::vector<Geometry> references;
    HostScene geometry_source;
    geometry_source.materials.emplace_back();
    Mesh mesh;
    mesh.vertices = {{.position = {.2f, -.1f, .3f}, .uv = {.1f, .2f}, .has_uv = true},
                     {.position = {1.4f, .2f, .5f}, .uv = {1.7f, -.4f}, .has_uv = true},
                     {.position = {-.3f, 1.5f, -.2f}, .uv = {-.2f, 2.3f}, .has_uv = true}};
    mesh.triangles = {{0, 1, 2}};
    geometry_source.meshes.push_back(mesh);
    for (const auto &transform : transforms) {
        references.push_back(geometry(transform));
        geometry_source.instances.push_back({.object_to_world = transform});
    }
    const auto scene = upload_geometry(device, geometry_source);
    struct Case {
        unsigned instance, material;
        double b1, b2, cone;
        D wo;
    };
    std::vector<Case> cases;
    std::vector<float4> inputs;
    for (unsigned instance = 0; instance < transforms.size(); ++instance)
        for (unsigned material = 0; material < source.materials.size(); ++material)
            for (const auto [cone, cosine] : std::array<std::pair<float, float>, 6>{
                     {{0, 1}, {.002f, 1}, {.05f, .3f}, {.5f, .3f}, {5, .3f}, {1e-7f, 0}}}) {
                const auto &g = references[instance];
                const auto wo =
                    unpacked(packed(g.normal * cosine + norm(g.e1) * std::sqrt(1. - double(cosine) * cosine)));
                const double b1 = float(.23), b2 = float(.31);
                cases.push_back({instance, material, b1, b2, cone, wo});
                inputs.push_back({float(instance), float(material), float(b1), float(b2)});
                inputs.push_back({float(wo.x), float(wo.y), float(wo.z), cone});
            }
    auto input = require(device.create_buffer<float4>(inputs));
    auto output = device.create_buffer<float4>(cases.size() * 5);
    Kernel1D kernel = [&](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto record = in.read(i * 2u), direction = in.read(i * 2u + 1u);
        const Hit hit{Bool{true}, Float{1.f}, cast<std::uint32_t>(extract<0>(record)), UInt{0u},
                      make_float2(extract<2>(record), extract<3>(record))};
        const auto surface = sowilo::dsl::surface_interaction(scene, hit, sowilo::dsl::xyz(direction), extract<3>(direction));
        const auto material = sowilo::dsl::material_parameters(table, cast<std::uint32_t>(extract<1>(record)), surface);
        out.write(i * 5u, sowilo::dsl::pack(surface.position.load(), surface.footprint_u.load()));
        out.write(i * 5u + 1u, sowilo::dsl::pack(surface.ng.load(), surface.footprint_v.load()));
        out.write(i * 5u + 2u, make_float4(extract<0>(surface.uv.load()), extract<1>(surface.uv.load()),
                                           material.alpha.load(), material.eta.load()));
        out.write(i * 5u + 3u, sowilo::dsl::pack(material.color.load(), cast<float>(material.kind.load())));
        out.write(i * 5u + 4u, sowilo::dsl::pack(material.absorption.load(), material.thickness.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(cases.size()), 32u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned i = 0; i < cases.size(); ++i) {
        const auto &c = cases[i];
        const auto &g = references[c.instance];
        const auto &m = source.materials[c.material];
        const auto position = g.p0 + g.e1 * c.b1 + g.e2 * c.b2;
        const auto width = c.cone / std::max(std::abs(dot(g.normal, c.wo)), 1e-6);
        const auto width_u = width * std::sqrt(dot(g.grad_u, g.grad_u));
        const auto width_v = width * std::sqrt(dot(g.grad_v, g.grad_v));
        const auto u = .1 + 1.6 * c.b1 - .3 * c.b2, v = .2 - .6 * c.b1 + 2.1 * c.b2;
        for (unsigned k = 0; k < 3; ++k) {
            near(actual[i * 5][k], position[k], "transformed barycentric surface position");
            near(actual[i * 5 + 1][k], g.normal[k], "transformed winding normal");
        }
        near(actual[i * 5][3], width_u, "nonzero U footprint from FP64 metric gradients");
        near(actual[i * 5 + 1][3], width_v, "nonzero V footprint from FP64 metric gradients");
        near(actual[i * 5 + 2][0], u, "interpolated U");
        near(actual[i * 5 + 2][1], v, "interpolated V");
        const auto roughness = std::max(double(m.roughness), .001);
        near(actual[i * 5 + 2][2], m.remap_roughness ? roughness * roughness : roughness,
             "device consumes mapped alpha", 1e-6, 1e-11);
        near(actual[i * 5 + 2][3], m.ior, "device consumes IOR");
        Vec3 color = m.color;
        if (m.checker_index) {
            const auto &checker = source.checkers[*m.checker_index];
            const auto a =
                coverage(u * checker.uv_scale[0] + checker.uv_offset[0], width_u * std::abs(checker.uv_scale[0]));
            const auto b =
                coverage(v * checker.uv_scale[1] + checker.uv_offset[1], width_v * std::abs(checker.uv_scale[1]));
            const auto odd = a * (1. - b) + b * (1. - a);
            color = checker.even * float(1. - odd) + checker.odd * float(odd);
        }
        near(actual[i * 5 + 3][0], color[0], "filtered material color R");
        near(actual[i * 5 + 3][1], color[1], "filtered material color G");
        near(actual[i * 5 + 3][2], color[2], "filtered material color B");
        check(actual[i * 5 + 3][3] == (m.kind == MaterialKind::Plastic ? 1 : 0), "device consumes material kind");
        near(actual[i * 5 + 4][0], m.absorption[0], "device absorption R");
        near(actual[i * 5 + 4][1], m.absorption[1], "device absorption G");
        near(actual[i * 5 + 4][2], m.absorption[2], "device absorption B");
        near(actual[i * 5 + 4][3], m.thickness, "device coating thickness");
    }
}
void image_values(Device &device) {
    HostScene scene;
    scene.images = {{"corners", {2, 2, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}}}, {}, {1, 1}, {0, 0}}};
    Material m;
    m.image_index = 0u;
    scene.materials.push_back(m);
    const auto table = upload_scene_materials(device, scene);
    std::vector<float2> uv{{.25f, .75f}, {.75f, .75f}, {.25f, .25f}, {.75f, .25f}, {.5f, .5f}, {-.75f, 1.75f}, {0, 0}};
    std::vector<Vec3> expected{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}, {.5f, .5f, .5f}, {1, 0, 0}, {.5f, .5f, .5f}};
    auto input = require(device.create_buffer<float2>(uv));
    auto output = device.create_buffer<float3>(uv.size());
    Kernel1D kernel = [&](BufferRead<float2> in, BufferWrite<float3> out) {
        const auto i = dispatch_id().x;
        sowilo::dsl::Surface surface;
        surface.uv.store(in.read(i));
        out.write(i, sowilo::dsl::material_parameters(table, UInt{0u}, surface).color.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(uv.size()), 32u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned i = 0; i < uv.size(); ++i) {
        near(actual[i][0], expected[i][0], "image red");
        near(actual[i][1], expected[i][1], "image green");
        near(actual[i][2], expected[i][2], "image blue");
    }
    scene.materials[0].image_index = 1u;
    rejects([&] { (void)upload_scene_materials(device, scene); }, "image index");
    scene.materials[0].image_index = 0u;
    scene.images[0].image.pixels[0][0] = 2.f;
    rejects([&] { (void)upload_scene_materials(device, scene); }, "image reflectance");
}
void mip_values(Device &device) {
    RgbaPixels odd{3, 5, std::vector<float>(3 * 5 * 4)};
    odd.pixels[odd.pixels.size() - 4] = 1.f;
    for (const auto &level : build_mip_chain(odd)) {
        double sum = 0.;
        for (std::size_t i = 0; i < level.pixels.size(); i += 4) sum += level.pixels[i];
        near(sum / (level.width * level.height), 1. / 15., "odd mip levels preserve edge energy");
    }
    rejects([] { (void)build_mip_chain({0, 1, {}}); }, "dimensions");

    HostScene host;
    host.materials.push_back(Material{});
    ImageTexture image;
    image.name = "grid";
    image.image = {4, 4, {}};
    for (const float value : {0, 0, 1, 1, 0, 9, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0})
        image.image.pixels.push_back({value / 15.f, value / 15.f, value / 15.f});
    host.images.push_back(image);
    for (const float scale : {2.f, -2.f, 0.f}) {
        ImageTexture view;
        view.name = "mapped grid";
        view.shared_pixels = 0u;
        view.uv_scale = {scale, scale};
        view.uv_offset = {.375f * (1.f - scale), .625f * (1.f - scale)};
        host.images.push_back(view);
    }
    image.image = {64, 1, std::vector<Vec3>(64)};
    image.image.pixels.back() = {1, 1, 1};
    host.images.push_back(image);
    image.image = {3, 3, std::vector<Vec3>(9)};
    image.image.pixels.back() = {1, 1, 1};
    host.images.push_back(image);
    const auto materials = upload_scene_materials(device, host);
    const auto info = require(materials.textures.images.info.download());
    check(info[4][3] == 7u, "large textures keep every mip level through 1x1");
    check(info[0][2] == info[1][2] && info[0][2] == info[2][2], "mapped views share mip storage");
    const std::vector<float2> queries{{0, .25f}, {0, .5f},  {0, 1},   {0, 2}, {0, std::sqrt(2.f) / 4.f},
                                      {1, .25f}, {2, .25f}, {3, 100}, {4, 1}, {5, 1}};
    const auto input = require(device.create_buffer<float2>(queries));
    auto output = device.create_buffer<float>(queries.size());
    Kernel1D kernel = [materials](BufferRead<float2> requests, BufferWrite<float> out) {
        const auto i = dispatch_id().x;
        const auto request = requests.read(i);
        const auto value = sowilo::dsl::image_sample(materials.textures.images, cast<std::uint32_t>(extract<0>(request)),
                                             sowilo::dsl::make_float2(.375f, .625f), extract<1>(request), extract<1>(request));
        out.write(i, extract<0>(value));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(queries.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    const std::array expected{.6,      .109375, 17. / 240., 17. / 240., (.6 + .109375) / 2.,
                              .109375, .109375, .6,         1. / 64.,   1. / 9.};
    for (unsigned i = 0; i < expected.size(); ++i) near(actual[i], expected[i], "mip lookup " + std::to_string(i));
    host.images[0].alpha.assign(16, std::numeric_limits<float>::quiet_NaN());
    rejects([&] { (void)upload_scene_materials(device, host); }, "image alpha");
}
void transmission_values(Device &device) {
    HostScene host;
    Material leaf{.name = "leaf", .kind = MaterialKind::DiffuseTransmission, .color = {.2f, .3f, .4f}};
    leaf.transmittance = {.1f, .2f, .3f};
    leaf.diffuse_scale = .5f;
    host.materials.push_back(leaf);
    leaf.transmittance_texture = ColorTextureRef{2u};
    leaf.diffuse_scale = 3.f;
    host.materials.push_back(leaf);
    host.textures = {{.name = "color", .value = {.3f, .6f, .9f}},
                     {.name = "scale", .value = {.5f, .5f, .5f}},
                     {.name = "product", .operation = TextureOperation::Scale, .first = 0, .second = 1}};
    const auto materials = upload_scene_materials(device, host);
    check(has_feature(materials.features, MaterialFeature::DiffuseTransmission),
          "diffuse transmission feature specialization");
    auto output = device.create_buffer<float4>(4);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const sowilo::dsl::Surface surface{Float3{float3{}},
                                   Float3{float3{0, 0, 1}},
                                   Float3{float3{0, 0, 1}},
                                   Float3{float3{0, 0, 1}},
                                   Float2{float2{}},
                                   Float{0.f},
                                   Float{0.f}};
        const auto m = sowilo::dsl::material_parameters(materials, i, surface);
        out.write(i * 2u, sowilo::dsl::pack(m.color.load(), cast<float>(m.kind.load())));
        out.write(i * 2u + 1u, sowilo::dsl::pack(m.transmittance.load(), Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 2u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const std::array<float4, 4> expected{
        {{.1f, .15f, .2f, 5}, {.05f, .1f, .15f, 0}, {.6f, .9f, 1, 5}, {.45f, .9f, 1, 0}}};
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned c = 0; c < 4; ++c)
            near(values[i][c], expected[i][c], "constant and textured transmittance scale and clamp independently");
    host.materials[0].diffuse_scale = -1;
    rejects([&] { (void)upload_scene_materials(device, host); }, "diffuse scale");
    host.materials[0].diffuse_scale = 1;
    host.materials[0].transmittance[0] = 1.01f;
    rejects([&] { (void)upload_scene_materials(device, host); }, "transmittance");
    host.materials[0].transmittance[0] = 0;
    host.textures[0].value_type = TextureValue::Float;
    host.textures[0].value = {.3f, .3f, .3f};
    host.materials[1].transmittance_texture = ColorTextureRef{0u};
    rejects([&] { (void)upload_scene_materials(device, host); }, "type");
}
void layered_values(Device &device) {
    HostScene host;
    Material diffuse{.kind = MaterialKind::CoatedDiffuse, .roughness = 0};
    diffuse.layer_albedo = {.2f, .4f, .6f};
    diffuse.phase_g = .3f;
    host.materials.push_back(diffuse);
    Material metal{.kind = MaterialKind::CoatedConductor,
                   .eta = {.3f, .6f, .9f},
                   .k = {3, 4, 5},
                   .roughness = .2f,
                   .ior = 1.5f,
                   .remap_roughness = false};
    metal.substrate_roughness = .3f;
    host.materials.push_back(metal);
    metal.conductor_reflectance = true;
    metal.ior = 2;
    metal.roughness = 0;
    metal.color_texture = ColorTextureRef{0};
    host.materials.push_back(metal);
    host.textures.push_back({.name = "metal color", .value = {.36f, .64f, 1.f}});
    const auto materials = upload_scene_materials(device, host);
    check(has_feature(materials.features, MaterialFeature::CoatedDiffuse) &&
              has_feature(materials.features, MaterialFeature::CoatedConductor) &&
              has_feature(materials.features, MaterialFeature::LayerScattering),
          "layer feature flags");
    auto output = device.create_buffer<float4>(9);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto surface = sowilo::dsl::coating::bottom_surface(Float3{float3{0, 0, 1}});
        const auto m = sowilo::dsl::material_parameters(materials, i, surface);
        out.write(i * 3u, sowilo::dsl::pack(m.color.load(), m.alpha.load()));
        out.write(i * 3u + 1u, sowilo::dsl::pack(m.absorption.load(), m.substrate_alpha.load()));
        out.write(i * 3u + 2u, sowilo::dsl::pack(m.layer_albedo.load(), m.phase_g.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 3u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    near(values[0][3], 0, "smooth coated diffuse stays delta at device upload");
    for (unsigned c = 0; c < 3; ++c) {
        near(values[2][c], .2 * (c + 1), "RGB layer albedo upload");
        near(values[3][c], .2 * (c + 1), "conductor eta relative to interface IOR");
        near(values[4][c], double(c + 3) / 1.5, "conductor k relative to interface IOR");
        near(values[6][c], .5, "reflectance parameterization uses unit eta before relative IOR");
        const double r = c == 0 ? .36f : c == 1 ? .64f : .9999f;
        near(values[7][c], std::sqrt(r / (1 - r)), "textured conductor Fresnel conversion");
    }
    near(values[2][3], .3, "HG anisotropy upload");
    near(values[4][3], .3, "independent substrate roughness");
    near(values[6][3], 0, "smooth top and rough metal substrate remain distinct");
    host.materials[0].phase_g = 2;
    rejects([&] { (void)upload_scene_materials(device, host); }, "phase g");
    host.materials[0].phase_g = 0;
    host.materials[0].layer_albedo[0] = 1.01f;
    rejects([&] { (void)upload_scene_materials(device, host); }, "layer albedo");
    host.materials[0].layer_albedo[0] = 0;
    host.materials[1].substrate_roughness = 0;
    rejects([&] { (void)upload_scene_materials(device, host); }, "rough substrate");
}
void extended_materials(Device &device) {
    HostScene host;
    Material metal{.kind = MaterialKind::Conductor, .eta = {.2f, .5f, .9f}, .k = {3, 3, 3}, .roughness = .3f};
    metal.u_roughness = .2f;
    metal.v_roughness = .8f;
    host.materials = {metal, Material{.kind = MaterialKind::ThinDielectric}, Material{.kind = MaterialKind::Mix}};
    host.materials[2].first_material = 0;
    host.materials[2].second_material = 1;
    host.materials[2].mix_amount = .25f;
    const auto materials = upload_scene_materials(device, host);
    auto output = device.create_buffer<float4>(4096);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto u = (cast<float>(i) + .5f) / 4096.f;
        auto surface = sowilo::dsl::coating::bottom_surface(Float3{float3{0, 0, 1}});
        const auto m = sowilo::dsl::material_parameters(materials, UInt{0u}, surface);
        const auto thin = sowilo::dsl::material_parameters(materials, UInt{1u}, surface);
        const auto event = sowilo::dsl::sample_thin_dielectric(thin, surface, u);
        const auto branch = sowilo::dsl::resolve_material(materials, UInt{2u}, surface, u);
        const auto wm = sowilo::dsl::normalized(sowilo::dsl::make_float3(.4f, .2f, 1.f));
        out.write(i, sowilo::dsl::make_float4(sowilo::dsl::ggx_D(wm, m.alpha.load(), sowilo::dsl::alpha_y(m)), event.pdf.value.load(),
                                      extract<2>(event.wi.load()), cast<float>(branch)));
        if_(!sowilo::dsl::valid_scatter_pdf(event) | (event.eta.load() != 1.f) | (extract<0>(event.weight.load()) != 1.f),
            [&] { out.write(i, float4{-1, -1, 0, 0}); });
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 4096u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const double n = std::sqrt(1.2), x = .4 / n, y = .2 / n, z = 1 / n, ax = .04, ay = .64;
    const double denominator = x * x / (ax * ax) + y * y / (ay * ay) + z * z;
    const double expected = 1 / (std::acos(-1.) * ax * ay * denominator * denominator);
    unsigned reflected = 0, mixed = 0;
    for (const auto &v : values) {
        near(v[0], expected, "anisotropic GGX independent density");
        const bool reflection = v[2] > 0;
        near(v[1], reflection ? 1. / 13 : 12. / 13, "thin sheet sums repeated internal reflections");
        reflected += reflection;
        mixed += v[3] == 1;
    }
    check(std::abs(double(reflected) / 4096 - 1. / 13) < 1. / 4096, "thin glass energy split");
    check(mixed == 1024, "mix coefficient selects the second material");
    host.materials[2].first_material = 2;
    rejects([&] { (void)upload_scene_materials(device, host); }, "cycle");
}
void anisotropic_normal_moments(Device &device) {
    constexpr unsigned count = 32768;
    auto output = device.create_buffer<float4>(count);
    Kernel1D kernel = [](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto u = cast<float>(sowilo::sampling::pcg_hash(i * 2u) >> 8u) * 0x1p-24f;
        const auto v = cast<float>(sowilo::sampling::pcg_hash(i * 2u + 1u) >> 8u) * 0x1p-24f;
        const auto normal = sowilo::dsl::ggx_visible_normal(Float3{float3{0, 0, 1}}, Float{.2f}, Float{.7f}, u, v);
        out.write(i, sowilo::dsl::pack(normal * normal, extract<2>(normal)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    std::array<double, 4> actual{}, expected{};
    for (auto v : require(output.download()))
        for (unsigned k = 0; k < 4; ++k) actual[k] += double(v[k]) / count;
    // Independent hemisphere quadrature of D(m)*cos(theta), valid for wo=(0,0,1).
    constexpr unsigned n = 1024;
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < n; ++j) {
            const double z = (i + .5) / n, phi = 2 * std::acos(-1.) * (j + .5) / n;
            const double x = std::sqrt(1 - z * z) * std::cos(phi), y = std::sqrt(1 - z * z) * std::sin(phi);
            const double q = x * x / .04 + y * y / .49 + z * z;
            const double density = z / (std::acos(-1.) * .2 * .7 * q * q) * 2 * std::acos(-1.) / (n * n);
            const std::array moment{x * x, y * y, z * z, z};
            for (unsigned k = 0; k < 4; ++k) expected[k] += moment[k] * density;
        }
    for (unsigned k = 0; k < 4; ++k)
        check(std::abs(actual[k] - expected[k]) < .008, "anisotropic VNDF agrees with independent moment integrals");
}

void material_dispatch_contract(Device &device) {
    constexpr std::array kinds{MaterialKind::Matte,           MaterialKind::Plastic,
                               MaterialKind::Conductor,       MaterialKind::Dielectric,
                               MaterialKind::CoatedDiffuse,   MaterialKind::DiffuseTransmission,
                               MaterialKind::CoatedConductor, MaterialKind::Interface,
                               MaterialKind::ThinDielectric,  MaterialKind::Mix};
    HostScene host;
    for (auto kind : kinds)
        host.materials.push_back(
            Material{.kind = kind, .color = {.6f, .7f, .8f}, .eta = {.2f, .5f, .9f}, .k = {3, 3, 3}, .roughness = .3f});
    host.materials.back().first_material = 0;
    host.materials.back().second_material = 8;
    host.materials.back().mix_amount = .25f;
    const auto materials = upload_scene_materials(device, host);
    const auto tags = require(materials.kinds.download());
    for (unsigned i = 0; i != kinds.size(); ++i)
        check(tags[i] == i && material_tag(kinds[i]) == i, "stable uploaded MaterialKind tag");
    constexpr unsigned count = kinds.size() * 2, rows = 4;
    auto actual = device.create_buffer<float4>(count * rows), expected = device.create_buffer<float4>(count * rows);
    auto decoded = device.create_buffer<uint2>(count);
    Kernel1D kernel = [&](BufferWrite<float4> out, BufferWrite<float4> reference, BufferWrite<uint2> labels) {
        const auto i = dispatch_id().x, root = i / 2u;
        const auto draw = (cast<float>(i % 2u) + .25f) * .5f;
        auto surface = sowilo::dsl::coating::bottom_surface(Float3{float3{0, 0, 1}});
        const auto leaf = sowilo::dsl::resolve_material(materials, root, surface, draw);
        const auto material = sowilo::dsl::material_parameters(materials, leaf, surface);
        labels.write(i, sowilo::dsl::make_uint2(leaf, material.kind.load()));
        const auto wi = sowilo::dsl::normalized(Float3{float3{.2f, .1f, 1.f}});
        auto store = [&](auto &target, const sowilo::dsl::Evaluation &evaluation, const sowilo::dsl::Scatter &scatter) {
            target.write(i * rows, sowilo::dsl::pack(evaluation.f.load(), evaluation.pdf.value.load()));
            target.write(i * rows + 1u, sowilo::dsl::pack(scatter.wi.load(), scatter.pdf.value.load()));
            target.write(i * rows + 2u, sowilo::dsl::pack(scatter.weight.load(), scatter.eta.load()));
            target.write(i * rows + 3u, sowilo::dsl::make_float4(cast<float>(evaluation.pdf.measure.load()),
                                                         cast<float>(scatter.pdf.measure.load()),
                                                         cast<float>(scatter.flags.load()), 0.f));
        };
        store(out, sowilo::dsl::evaluate_bsdf(materials.features, material, surface, wi),
              sowilo::dsl::sample_bsdf(materials.features, material, surface, draw, Float{.3f}, Float{.7f}));
        // Select the reference algorithm from the host fixture, independently of
        // the uploaded tag. Existing tests retain each algorithm's numeric oracle.
        auto direct = [&](MaterialKind kind) {
            using namespace sowilo::dsl;
            const auto mode = TransportMode::Radiance;
            const Float u{.3f}, v{.7f};
            Evaluation evaluation{Float3{float3{}}, solid_angle_pdf(Float{0.f})};
            auto scatter = null_scatter();
            switch (kind) {
            case MaterialKind::Matte:
                evaluation.store(evaluate_matte(material, surface, wi, mode));
                scatter.store(sample_matte(material, surface, u, v, mode));
                break;
            case MaterialKind::Plastic:
                evaluation.store(evaluate_plastic(material, surface, wi, mode));
                scatter.store(sample_plastic(material, surface, draw, u, v, mode));
                break;
            case MaterialKind::Conductor:
                evaluation.store(evaluate_conductor(material, surface, wi, mode));
                scatter.store(sample_conductor(material, surface, draw, u, v, mode));
                break;
            case MaterialKind::Dielectric:
                evaluation.store(evaluate_dielectric(material, surface, wi, mode));
                scatter.store(sample_dielectric(material, surface, draw, u, v, mode));
                break;
            case MaterialKind::CoatedDiffuse:
            case MaterialKind::CoatedConductor: {
                const bool conductor = kind == MaterialKind::CoatedConductor;
                evaluation.store(coating::evaluate(material, surface, wi, mode, conductor, false));
                scatter.store(coating::sample(material, surface, draw, u, v, mode, conductor, false));
                break;
            }
            case MaterialKind::DiffuseTransmission:
                evaluation.store(evaluate_diffuse_transmission(material, surface, wi, mode));
                scatter.store(sample_diffuse_transmission(material, surface, draw, u, v, mode));
                break;
            case MaterialKind::ThinDielectric:
                scatter.store(sample_thin_dielectric(material, surface, draw));
                break;
            case MaterialKind::Interface:
            case MaterialKind::Mix:
                break;
            }
            store(reference, evaluation, scatter);
        };
        for (unsigned index = 0; index != kinds.size(); ++index)
            if_(root == index, [&] {
                if (kinds[index] == MaterialKind::Mix)
                    if_else(
                        draw < .25f, [&] { direct(MaterialKind::ThinDielectric); },
                        [&] { direct(MaterialKind::Matte); });
                else
                    direct(kinds[index]);
            });
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(actual, expected, decoded), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto a = require(actual.download()), b = require(expected.download());
    const auto labels = require(decoded.download());
    for (unsigned i = 0; i != count; ++i) {
        const auto leaf = i / 2u == 9u ? (i % 2u == 0u ? 8u : 0u) : i / 2u;
        check(labels[i][0] == leaf && labels[i][1] == material_tag(kinds[leaf]),
              "uploaded material resolves and decodes the expected leaf");
        for (unsigned row = 0; row != rows; ++row)
            for (unsigned lane = 0; lane != 4; ++lane)
                near(a[i * rows + row][lane], b[i * rows + row][lane], "uploaded material BSDF dispatch", 0, 0);
    }
}

void plastic_absorption_contract(Device &device) {
    const auto bound = std::numeric_limits<float>::max() / 4'000'000.f;
    Material zero{.kind = MaterialKind::Plastic};
    check(zero_absorption_plastic(zero), "zero plastic classification");
    zero.absorption = {-0.f, 0.f, -0.f};
    zero.thickness = bound;
    check(zero_absorption_plastic(zero), "signed zero and safe thickness boundary");
    auto unsafe = zero;
    unsafe.thickness = std::nextafter(bound, INFINITY);
    check(!zero_absorption_plastic(unsafe), "unsafe thickness must retain original formula");
    auto overflow = zero;
    overflow.thickness = std::numeric_limits<float>::max();
    check(!zero_absorption_plastic(overflow), "overflowing optical paths must retain zero times infinity");
    auto absorbing = zero;
    absorbing.thickness = .01f;
    absorbing.absorption[0] = std::numeric_limits<float>::denorm_min();
    check(!zero_absorption_plastic(absorbing), "nonzero absorption must not be rounded away");

    for (unsigned mode = 0; mode < 3; ++mode) {
        HostScene host;
        zero.thickness = mode == 0 ? bound : .01f;
        host.materials = mode == 0 ? std::vector{zero} : mode == 1 ? std::vector{absorbing, unsafe, overflow}
                                                                  : std::vector{zero, absorbing, unsafe, overflow};
        host.textures = {{.name = "plastic color", .value = {.2f, .5f, .8f}},
                         {.name = "plastic roughness", .value_type = TextureValue::Float,
                          .value = {.12f, .12f, .12f}}};
        for (auto &material : host.materials) {
            material.color_texture = ColorTextureRef{0u};
            material.roughness_texture = FloatTextureRef{1u};
        }
        if (mode == 2) {
            Material mix{.kind = MaterialKind::Mix};
            mix.first_material = 0;
            mix.second_material = 1;
            host.materials.push_back(mix);
            mix.first_material = 4;
            mix.second_material = 3;
            host.materials.push_back(mix);
        }
        const auto materials = upload_scene_materials(device, host);
        check(has_feature(materials.features, MaterialFeature::ZeroAbsorptionPlastic) == (mode != 1),
              "zero plastic scene feature");
        check(!materials.zero_absorption.empty() == (mode == 2), "classification buffer only for mixed materials");
        constexpr unsigned draws = 16, rows = 3;
        const auto count = static_cast<unsigned>(host.materials.size()) * draws;
        auto output = device.create_buffer<float4>(count * rows * 2);
        Kernel1D kernel = [&](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            const auto id = dispatch_id().x;
            const auto draw = (cast<float>(id % draws) + .5f) / float(draws);
            Var<float> cosine = draw * draw;
            if_(id % draws == 0u, [&] { cosine.store(2e-8f); });
            auto surface = coating::bottom_surface(normalized(make_float3(.2f, .1f, cosine.load())));
            const auto leaf = resolve_material(materials, id / draws, surface, draw);
            const auto loaded = material_parameters(materials, leaf, surface);
            BsdfParameters m{UInt{0u}, Float3{float3{}}, Float3{float3{}}, Float{0.f}, Float{1.f}, Float{0.f}};
            m.store(loaded); // Copy must retain the selected mix leaf's classification.
            const auto wi = normalized(make_float3(.3f, .2f, cosine.load()));
            for (unsigned reference = 0; reference < 2; ++reference) {
                const auto policy = reference ? PlasticAbsorption::Full : plastic_absorption(materials.features);
                const auto evaluation = evaluate_plastic(m, surface, wi, TransportMode::Radiance, policy);
                const auto sampled = sample_plastic(m, surface, draw, Float{.3f}, Float{.7f},
                                                    TransportMode::Radiance, policy);
                const auto base = (id * 2u + reference) * rows;
                out.write(base, pack(evaluation.f.load(), evaluation.pdf.value.load()));
                out.write(base + 1u, pack(sampled.wi.load(), sampled.pdf.value.load()));
                out.write(base + 2u, pack(sampled.weight.load(), cast<float>(sampled.flags.load())));
            }
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), count));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned i = 0; i < count; ++i)
            for (unsigned row = 0; row < rows; ++row)
                for (unsigned c = 0; c < 4; ++c) {
                    const auto a = values[(i * 2) * rows + row][c];
                    const auto b = values[(i * 2 + 1) * rows + row][c];
                    check(std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b),
                          "plastic absorption specialization must preserve exact values");
                }
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        host_validation(device);
        device_values(device);
        image_values(device);
        mip_values(device);
        transmission_values(device);
        layered_values(device);
        extended_materials(device);
        material_dispatch_contract(device);
        plastic_absorption_contract(device);
        anisotropic_normal_moments(device);
        std::cout << checks << " material and UV footprint checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
