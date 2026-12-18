#include <runes/runtime/diagnostics.hpp>
#include "scene/build_materials.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "surface/material_scattering.hpp"
#include "mip_reference.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include "test_device.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <string>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
sowilo::dsl::Surface flat_surface(sowilo::dsl::Float3 wo) {
    return {Float3{float3{}}, Float3{float3{0, 0, 1}}, Float3{float3{0, 0, 1}}, wo};
}
unsigned checks = 0;
void check(bool value, const std::string &message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, const std::string &message, double relative = 5e-5, double absolute = 2e-6) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= absolute + relative * std::abs(expected),
          message + ": actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}
template <class Pipeline> void precision_dump(const Pipeline &pipeline, const std::string &name) {
    const auto *directory = std::getenv("SOWILO_PRECISION_DUMP_DIR");
    if (!directory || !*directory) return;
    const auto base = std::filesystem::path{directory} / ("precision-" + name);
    std::filesystem::create_directories(base.parent_path());
    std::ofstream(base.string() + ".ir") << ir::dump(*pipeline.prepared_ir());
    std::ofstream(base.string() + ".source") << pipeline.generated_source();
}
bool parity_value(float actual, float expected, bool color) {
    if (std::bit_cast<std::uint32_t>(actual) == std::bit_cast<std::uint32_t>(expected)) return true;
    if (!std::isfinite(actual) || !std::isfinite(expected) || actual == 0.f || expected == 0.f) return false;
    if (color)
        return std::abs(static_cast<double>(actual) - expected) <=
               1e-6 + 1e-5 * std::abs(static_cast<double>(expected));
    return false;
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
    for (unsigned i = 0; i < scene.checkers.size(); ++i)
        scene.textures.push_back({.name = "checker", .operation = TextureOperation::Checker, .first = i});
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
                    .color_texture = ColorTextureRef{0u}};
    scene.materials.push_back(narrow);
    narrow.name = "remapped";
    narrow.remap_roughness = true;
    narrow.color_texture = ColorTextureRef{1u};
    scene.materials.push_back(narrow);
    narrow.name = "zero roughness";
    narrow.roughness = 0.f;
    narrow.color_texture.reset();
    scene.materials.push_back(narrow);
    narrow.name = "rough";
    narrow.roughness = .4f;
    scene.materials.push_back(narrow);
    return scene;
}
void host_validation(Device &device) {
    auto source = materials();
    const auto table = upload_scene_materials(device, source);
    const auto coefficients = require(table.coefficients.download());
    near(coefficients[1].alpha, .001, "unremapped alpha .001", 1e-6, 1e-11);
    near(coefficients[2].alpha, .000001, "remapped alpha .000001", 1e-6, 1e-11);
    near(coefficients[3].alpha, .000001, "roughness lower clamp occurs before squaring", 1e-6, 1e-11);
    near(coefficients[4].alpha, .16, "ordinary remapped roughness");
    check(coefficients[1].kind == material_tag(MaterialKind::Plastic) && !table.textures.checkers.empty(),
          "material tags and checker resources");
    const auto bindings = require(table.bindings.download());
    check(!bindings[1].remap_roughness && bindings[2].remap_roughness && bindings[1].checker == 0u &&
              bindings[2].checker == 1u && bindings[0].image == ~0u,
          "typed material bindings preserve boolean fields and row identity");
    const auto checkers = require(table.textures.checkers.download());
    check(checkers.size() == source.checkers.size(), "one record per checker");
    for (std::size_t i = 0; i < checkers.size(); ++i) {
        for (unsigned axis = 0; axis < 2; ++axis)
            check(checkers[i].scale[axis] == source.checkers[i].uv_scale[axis] &&
                      checkers[i].offset[axis] == source.checkers[i].uv_offset[axis],
                  "checker transforms survive typed upload/download");
        for (unsigned channel = 0; channel < 3; ++channel)
            check(checkers[i].even[channel] == source.checkers[i].even[channel] &&
                      checkers[i].odd[channel] == source.checkers[i].odd[channel],
                  "checker colors survive typed upload/download");
    }
    source.materials = {source.materials[0]};
    source.checkers.clear();
    source.textures.clear();
    const auto plain = upload_scene_materials(device, source);
    check(require(plain.coefficients.download())[0].kind == material_tag(MaterialKind::Matte) &&
              require(plain.bindings.download())[0].checker == ~0u,
          "plain material tag and no-checker sentinel");
    check(plain.textures.checkers.empty() && plain.textures.instructions.empty(),
          "unused texture resources need no placeholder uploads");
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
    bad_material([](Material &m) { m.color_texture = ColorTextureRef{2u}; }, "texture root index");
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
    const auto metal_coefficients = require(metals.coefficients.download());
    check(metal_coefficients[0].kind == 3u && metal_coefficients[1].kind == 2u,
          "device kind tags for dielectric and conductor");
    near(metal_coefficients[0].eta, 1.5, "dielectric IOR");
    near(metal_coefficients[1].color[0], .155, "conductor eta in color");
    near(metal_coefficients[1].absorption[0], 3.602, "conductor k in absorption");
    auto rough_delta = delta;
    rough_delta.materials[1].roughness = .2f;
    rough_delta.materials[1].remap_roughness = false;
    near(require(upload_scene_materials(device, rough_delta).coefficients.download())[1].alpha, .2,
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
    bad_delta([](Material &m) { m.color_texture = ColorTextureRef{0u}; }, "conductor color textures");
    auto bad_checker = [&](auto change, const char *message) {
        auto scene = materials();
        change(scene.checkers[0]);
        rejects([&] { (void)upload_scene_materials(device, scene); }, message);
    };
    bad_checker([&](Checker &c) { c.even[0] = nan; }, "texture product");
    bad_checker([](Checker &c) { c.odd[1] = 1.1f; }, "texture root");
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
        const auto surface =
            sowilo::dsl::triangle_surface(scene, hit, direction.xyz(), extract<3>(direction));
        const auto material = sowilo::dsl::material_parameters(table, cast<std::uint32_t>(extract<1>(record)), surface);
        out.write(i * 5u, sowilo::dsl::pack(surface.position, surface.footprint_u));
        out.write(i * 5u + 1u, sowilo::dsl::pack(surface.ng, surface.footprint_v));
        out.write(i * 5u + 2u,
                  make_float4(extract<0>(surface.uv), extract<1>(surface.uv), material.alpha, material.eta));
        out.write(i * 5u + 3u, sowilo::dsl::pack(material.color, cast<float>(material.kind)));
        out.write(i * 5u + 4u, sowilo::dsl::pack(material.absorption, material.thickness));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(cases.size())));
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
        if (m.color_texture) {
            const auto &checker = source.checkers[source.textures[m.color_texture->index].first];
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
    scene.textures.push_back({.name = "image", .operation = TextureOperation::Image});
    m.color_texture = ColorTextureRef{0u};
    scene.materials.push_back(m);
    const auto table = upload_scene_materials(device, scene);
    std::vector<float2> uv{{.25f, .75f}, {.75f, .75f}, {.25f, .25f}, {.75f, .25f}, {.5f, .5f}, {-.75f, 1.75f}, {0, 0}};
    std::vector<Vec3> expected{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}, {.5f, .5f, .5f}, {1, 0, 0}, {.5f, .5f, .5f}};
    auto input = require(device.create_buffer<float2>(uv));
    auto output = device.create_buffer<float3>(uv.size());
    Kernel1D kernel = [&](BufferRead<float2> in, BufferWrite<float3> out) {
        const auto i = dispatch_id().x;
        Var<sowilo::Surface> surface;
        surface.uv.store(in.read(i));
        out.write(i, sowilo::dsl::material_parameters(table, UInt{0u}, surface.load()).color);
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(uv.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned i = 0; i < uv.size(); ++i) {
        near(actual[i][0], expected[i][0], "image red");
        near(actual[i][1], expected[i][1], "image green");
        near(actual[i][2], expected[i][2], "image blue");
    }
    scene.textures[0].first = 1u;
    rejects([&] { (void)upload_scene_materials(device, scene); }, "image index");
    scene.textures[0].first = 0u;
    scene.images[0].image.pixels[0][0] = 2.f;
    rejects([&] { (void)upload_scene_materials(device, scene); }, "texture root must stay in [0,1]");
}
void anisotropic_images(Device &device) {
    HostScene host;
    host.materials.push_back(Material{});
    ImageTexture image;
    image.name = "orthogonal stripes";
    image.image = {8, 8, {}};
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) image.image.pixels.push_back({float(1 - x % 2), float(1 - y % 2), .25f});
    host.images.push_back(image);
    for (unsigned limit : {8u, 2u}) {
        ImageTexture view;
        view.name = "filtered";
        view.shared_pixels = 0;
        view.max_anisotropy = limit;
        host.images.push_back(view);
    }
    const auto materials = upload_scene_materials(device, host);
    constexpr unsigned requests = 6 + 3 * 8;
    auto output = device.create_buffer<float4>(requests);
    Kernel1D kernel = [materials](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        Var view = 1u;
        $if(i == 0u) { view = 0u; };
        $if(i == 3u) { view = 2u; };
        const auto u = Float3{float3{1, 0, 0}}, v = Float3{float3{0, 1, 0}}, n = Float3{float3{0, 0, 1}};
        Var wo = Float3{float3{std::sqrt(63.f) / 8.f, 0, .125f}};
        $if(i == 2u) { wo = float3{0, std::sqrt(63.f) / 8.f, .125f}; };
        $if(i == 4u) { wo = n; };
        Var metric = sowilo::dsl::projected_uv_footprint(u, v, n, wo, .125f).metric;
        $if(i == 5u) { metric = float3{.5f, .5f, .5f}; };
        // Probe the left limit, exact value and right limit at each tap count.
        $if(i >= 6u) {
            const auto index = i - 6u;
            const auto r = cast<float>(1u + index / 3u) + (cast<float>(index % 3u) - 1.f) * .0001f;
            metric = sowilo::dsl::make_float3(r * r / 64.f, 0.f, 1.f / 64.f);
        };
        out.write(i, sowilo::dsl::image_sample(materials.textures.images, view, Float2{float2{.0625f, .9375f}}, 1.f,
                                               1.f, metric));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), requests));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const std::array<float2, 5> expected{{{.5f, .5f}, {.5f, 1}, {1, .5f}, {.5f, .5f}, {1, 1}}};
    for (unsigned i = 0; i < expected.size(); ++i) {
        near(values[i][0], expected[i][0], "anisotropic footprint U");
        near(values[i][1], expected[i][1], "anisotropic footprint V");
        near(values[i][2], .25, "constant color");
        near(values[i][3], 1., "constant coverage");
    }
    // A rank-one footprint rotated by 45 degrees crosses the repeat seam.
    double diagonal = 0.;
    for (int tap = 0; tap < 8; ++tap) {
        const double coordinate = (tap - 3.5) / std::sqrt(2.);
        diagonal += std::abs(std::fmod(coordinate + 8., 2.) - 1.) / 8.;
    }
    near(values[5][0], diagonal, "rotated footprint U");
    near(values[5][1], diagonal, "rotated footprint V");
    for (unsigned i = 6; i < requests; i += 3) {
        const auto label = "anisotropic tap transition " + std::to_string(1 + (i - 6) / 3);
        for (unsigned c = 0; c < 4; ++c) {
            near(values[i][c], values[i + 1][c], label + " left limit", 0., .0003);
            near(values[i + 2][c], values[i + 1][c], label + " right limit", 0., .0003);
        }
        for (unsigned j = i; j < i + 3; ++j) {
            near(values[j][2], .25, label + " constant color");
            near(values[j][3], 1., label + " coverage");
        }
    }
    host.images[1].max_anisotropy = 17;
    rejects([&] { (void)upload_scene_materials(device, host); }, "max_anisotropy");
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
        const auto value =
            sowilo::dsl::image_sample(materials.textures.images, cast<std::uint32_t>(extract<0>(request)),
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
        out.write(i * 2u, sowilo::dsl::pack(m.color, cast<float>(m.kind)));
        out.write(i * 2u + 1u, sowilo::dsl::pack(m.transmittance, Float{0.f}));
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
void glass_diffuse_values(Device &device) {
    HostScene host;
    Material water{.kind = MaterialKind::DielectricDiffuseTransmission, .roughness = 0.f, .ior = 1.5f};
    water.transmittance = {.2f, .3f, .4f};
    water.diffuse_scale = .5f;
    host.materials.push_back(water);
    water.roughness = .2f;
    host.materials.push_back(water);
    const auto materials = upload_scene_materials(device, host);
    auto output = device.create_buffer<float4>(4);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const Float3 n = float3{0, 0, 1};
        const Float3 below = float3{0, 0, -1};
        const sowilo::dsl::Surface surface{Float3{float3{}}, n, n, n};
        const auto modes = materials.bsdf_candidates;
        const auto smooth = material_parameters(materials, UInt{0u}, surface);
        const auto evaluation = evaluate_bsdf(smooth, surface, below, TransportMode::Radiance, modes);
        out.write(0u, pack(evaluation.f, evaluation.pdf.value));
        const auto reflection = sample_bsdf(smooth, surface, Float{0.f}, Float{0.f}, Float{0.f},
                                            TransportMode::Radiance, modes);
        out.write(1u, make_float4(extract<0>(reflection.weight), reflection.pdf.value,
                                 cast<float>(is_delta(reflection)), extract<2>(reflection.wi)));
        const auto diffuse = sample_bsdf(smooth, surface, Float{.99f}, Float{0.f}, Float{0.f},
                                         TransportMode::Radiance, modes);
        out.write(2u, pack(diffuse.weight, cast<float>(transmits(diffuse))));
        const auto rough = material_parameters(materials, UInt{1u}, surface);
        const auto wi = normalize_safe(Float3{float3{.3f, 0, -1}}, 1e-30f);
        const auto glass = evaluate_dielectric(rough, surface, wi);
        const auto both = evaluate_bsdf(rough, surface, wi, TransportMode::Radiance, modes);
        out.write(3u, pack(both.f - glass.f, both.pdf.value - glass.pdf.value / 1.2f));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    constexpr float inv_pi = 1.f / std::numbers::pi_v<float>;
    constexpr float glass_probability = 1.f / 1.2f;
    for (unsigned channel = 0; channel < 3; ++channel) {
        const auto t = (.2f + .1f * channel) * .5f;
        near(actual[0][channel], t * inv_pi, "smooth glass retains continuous Lambertian transmission");
        near(actual[2][channel], t / (1.f - glass_probability), "diffuse whole-material sample weight");
        near(actual[3][channel], t * inv_pi, "rough glass and back diffuse add without renormalizing contributions");
    }
    near(actual[0][3], (1.f - glass_probability) * inv_pi, "continuous PDF excludes the smooth glass delta");
    near(actual[1][0], 1.2f, "glass delta weight compensates its branch probability");
    near(actual[1][1], .04f * glass_probability, "Fresnel reflection retains total delta probability");
    near(actual[1][2], 1.f, "smooth glass reflection remains discrete");
    near(actual[1][3], 1.f, "smooth glass reflection stays on the incident side");
    near(actual[2][3], 1.f, "back diffuse transmits");
    near(actual[3][3], (1.f - glass_probability) * inv_pi / std::sqrt(1.09f), "rough proposal density adds");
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
    check(has_feature(materials.features, MaterialFeature::Coating) &&
              has_feature(materials.features, MaterialFeature::Layered),
          "layer feature flags");
    check(materials.bsdf_candidates.tags().size() == 3 &&
              materials.bsdf_candidates.contains(material_tag(MaterialKind::Dielectric)) &&
              materials.bsdf_candidates.contains(material_tag(MaterialKind::Matte)) &&
              materials.bsdf_candidates.contains(material_tag(MaterialKind::Conductor)),
          "coats register only their leaf algorithms");
    auto output = device.create_buffer<float4>(9);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x;
        const auto surface = flat_surface(Float3{float3{0, 0, 1}});
        const auto stack = materials.stack_nodes->read(i);
        const auto top = materials.stack_nodes->read(materials.stack_interfaces->read(stack.offset));
        const auto bottom = materials.stack_nodes->read(materials.stack_interfaces->read(stack.offset + 1u));
        const auto interface = layered::leaf_parameters(materials, top, surface);
        const auto substrate = layered::leaf_parameters(materials, bottom, surface);
        const auto slab = materials.stack_media->read(stack.slab_offset);
        out.write(i * 3u, pack(substrate.color, interface.alpha));
        out.write(i * 3u + 1u, pack(substrate.absorption, substrate.alpha));
        out.write(i * 3u + 2u, pack(slab.albedo, slab.g));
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

void spectral_material_values(Device &device) {
    HostScene host;
    Material matte{.name = "spectral matte", .color_spectrum = SpectralCurve{{{400.f, .2f}, {600.f, .6f}}}};
    Material layered{.kind = MaterialKind::Layered, .interfaces = {0u}};
    Material metal{.kind = MaterialKind::Conductor,
                   .roughness = 0.f,
                   .eta_spectrum = SpectralCurve{{{360.f, .25f}, {830.f, .75f}}},
                   .k_spectrum = SpectralCurve{{{360.f, 2.f}, {830.f, 4.f}}}};
    Material glass{.name = "dispersive glass",
                   .kind = MaterialKind::Dielectric,
                   .roughness = 0.f,
                   .ior = 1.5f,
                   .abbe_number = 30.f};
    Material rough = glass;
    rough.roughness = .2f;
    Material sheet{.kind = MaterialKind::DiffuseTransmission,
                   .color = {.2f, .2f, .2f},
                   .diffuse_scale = 2.f,
                   .transmittance_spectrum = SpectralCurve{{{360.f, .1f}, {830.f, .9f}}}};
    Material coat{.kind = MaterialKind::CoatedConductor,
                  .roughness = 0.f,
                  .ior = 2.f,
                  .conductor_reflectance = true,
                  .color_spectrum = SpectralCurve{{{360.f, .36f}, {830.f, .64f}}}};
    auto filmed = metal;
    filmed.film_ior = 1.13f;
    filmed.film_thickness_nm = 300.f;
    host.materials = {matte, layered, metal, glass, rough, sheet, coat, filmed};
    rejects([&] { (void)upload_scene_materials(device, host); }, "requires spectral mode");
    auto invalid_scene = host;
    invalid_scene.materials[1].interfaces = {3u};
    rejects([&] { (void)upload_scene_materials(device, invalid_scene, nullptr, true); }, "cannot be children");
    invalid_scene = host;
    invalid_scene.instances.push_back({.material_index = 3u, .medium_interface = MediumInterface{}});
    rejects([&] { (void)upload_scene_materials(device, invalid_scene, nullptr, true); },
            "cannot define a medium boundary");

    const auto materials = upload_scene_materials(device, host, nullptr, true);
    const auto spectral_resources = prepare_spectral_resources(device);
    constexpr std::array wavelengths{450.f, 486.13f, 587.56f, 650.f, 656.27f};
    const auto input = require(device.create_buffer<float>(std::span{wavelengths}));
    constexpr unsigned rows = 6;
    auto output = device.create_buffer<float4>(wavelengths.size() * rows);
    Kernel1D kernel = [&](BufferRead<float> wavelengths, BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x;
        const SpectralContext spectral{spectral_resources, {wavelengths.read(i)}};
        const auto normal = flat_surface(Float3{float3{0, 0, 1}});
        const auto oblique = flat_surface(Float3{float3{.6f, 0, .8f}});
        auto parameters = [&](unsigned material, const sowilo::dsl::Surface &surface) {
            return material_parameters(materials, UInt{material}, surface, &spectral);
        };
        Var<unsigned> invalid = 0u;
        const auto diffuse = evaluate_bsdf(parameters(0, normal), normal, normal.wo);
        const auto stack =
            layered::evaluate(materials, UInt{1u}, normal, normal.wo, TransportMode::Radiance, invalid, &spectral);
        const auto stack_sample =
            layered::sample(materials, UInt{1u}, normal, TransportMode::Radiance, invalid, &spectral);
        out.write(i * rows, make_float4(extract<0>(diffuse.f), extract<0>(stack.f), extract<0>(stack_sample.weight),
                                        cast<float>(invalid.load())));

        const auto metal = parameters(2, normal);
        const auto reflected = sample_conductor(metal, normal, Float{0.f}, Float{0.f}, Float{0.f});
        out.write(i * rows + 1u, make_float4(extract<0>(metal.color), extract<0>(metal.absorption),
                                             extract<0>(reflected.weight), reflected.pdf.value));

        const auto glass = parameters(3, oblique);
        const auto transmitted = sample_dielectric(glass, oblique, Float{.99f}, Float{0.f}, Float{0.f});
        out.write(i * rows + 2u, make_float4(glass.eta, extract<0>(transmitted.wi), extract<0>(transmitted.weight),
                                             cast<float>(is_delta(transmitted) & transmits(transmitted))));
        const auto rough = parameters(4, oblique);
        const auto rough_sample = sample_dielectric(rough, oblique, Float{.99f}, Float{.3f}, Float{.2f});
        const auto rough_eval = evaluate_dielectric(rough, oblique, rough_sample.wi);
        out.write(i * rows + 3u, make_float4(rough_sample.pdf.value, rough_eval.pdf.value,
                                             cast<float>(transmits(rough_sample)), cast<float>(invalid.load())));

        const auto film = parameters(7, normal);
        const auto reflection = sample_conductor(film, normal, Float{0.f}, Float{0.f}, Float{0.f});
        out.write(i * rows + 5u, sowilo::dsl::pack(reflection.weight, film.film.z));
        const auto sheet = parameters(5, normal);
        const auto node = materials.stack_nodes->read(6u);
        const auto leaf = materials.stack_nodes->read(materials.stack_interfaces->read(node.offset + 1u));
        const auto substrate = layered::leaf_parameters(materials, leaf, normal, &spectral);
        out.write(i * rows + 4u, make_float4(extract<0>(sheet.color), extract<0>(sheet.transmittance),
                                             extract<0>(substrate.color), extract<0>(substrate.absorption)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(wavelengths.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < wavelengths.size(); ++i) {
        const double nm = wavelengths[i];
        const double rho = nm <= 600 ? .2 + .4 * (nm - 400) / 200 : 0.;
        const auto *value = values.data() + i * rows;
        near(value[0][0], rho / std::numbers::pi, "matte evaluates native reflectance at this wavelength");
        near(value[0][1], value[0][0], "single-interface stack preserves monochromatic leaf evaluation");
        near(value[0][2], rho, "single-interface stack preserves monochromatic leaf sample");
        check(value[0][3] == 0.f, "spectral stack numerical diagnostic");

        const double t = (nm - 360.) / 470.;
        const double eta = .25 + .5 * t, k = 2. + 2. * t;
        near(value[1][0], eta, "conductor samples eta independently from reflectance");
        near(value[1][1], k, "conductor samples k independently from reflectance");
        near(value[1][2], ((eta - 1) * (eta - 1) + k * k) / ((eta + 1) * (eta + 1) + k * k),
             "normal-incidence monochromatic complex Fresnel");
        const double film_index = 1.13;
        const double r01 = (1. - film_index) / (1. + film_index);
        const std::complex<double> substrate_index{eta, k};
        const auto r12 = (film_index - substrate_index) / (film_index + substrate_index);
        const auto wave = r12 * std::polar(1., 4. * std::numbers::pi * film_index * 300. / nm);
        const double target = std::norm((r01 + wave) / (1. + r01 * wave));
        near(value[5][3], nm, "film uses path wavelength");
        for (unsigned j = 0; j < 3; ++j) near(value[5][j], target, "smooth film spectral weight");
        near(value[1][3], 1., "smooth conductor retains discrete unit probability");

        const double b = .5 / (30. * (1. / (486.13 * 486.13) - 1. / (656.27 * 656.27)));
        const double n = 1.5 + b * (1. / (nm * nm) - 1. / (587.56 * 587.56));
        near(value[2][0], n, "wavelength-dependent relative IOR from Cauchy law");
        near(value[2][1], -.6 / n, "smooth dispersion follows Snell's law");
        near(value[2][2], 1. / (n * n), "spectral transmission applies radiance eta correction");
        check(value[2][3] == 1.f, "smooth dispersion retains a discrete transmission");
        check(value[3][0] > 0.f && value[3][2] == 1.f && value[3][3] == 0.f, "rough spectral transmission is valid");
        near(value[3][0], value[3][1], "rough spectral transmission sample and evaluation densities", .004);

        const double coat_reflectance = .36 + .28 * t;
        near(value[4][0], .4, "legacy gray reflectance remains constant before diffuse scale");
        near(value[4][1], std::min(2 * (.1 + .8 * t), 1.), "native transmittance scales and clamps at wavelength");
        near(value[4][2], .5, "coated conductor applies relative IOR after sampling the substrate");
        near(value[4][3], std::sqrt(coat_reflectance / (1 - coat_reflectance)),
             "coated conductor inverts its monochromatic reflectance into k");
    }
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
        auto surface = flat_surface(Float3{float3{0, 0, 1}});
        const auto m = sowilo::dsl::material_parameters(materials, UInt{0u}, surface);
        const auto thin = sowilo::dsl::material_parameters(materials, UInt{1u}, surface);
        const auto event = sowilo::dsl::sample_thin_dielectric(thin, surface, u);
        const auto branch = sowilo::dsl::resolve_material(materials, UInt{2u}, surface, u);
        const auto wm = runes::dsl::normalize_safe(sowilo::dsl::make_float3(.4f, .2f, 1.f), 1e-30f);
        out.write(i, sowilo::dsl::make_float4(sowilo::dsl::ggx_D(wm, m.alpha, sowilo::dsl::alpha_y(m)), event.pdf.value,
                                              extract<2>(event.wi), cast<float>(branch)));
        if_(!sowilo::dsl::valid_scatter_pdf(event) | (event.eta != 1.f) | (extract<0>(event.weight) != 1.f),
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

void material_dispatch_contract(Device &device, bool optimize = true) {
    constexpr std::array kinds{MaterialKind::Matte,           MaterialKind::Plastic,
                               MaterialKind::Conductor,       MaterialKind::Dielectric,
                               MaterialKind::CoatedDiffuse,   MaterialKind::DiffuseTransmission,
                               MaterialKind::CoatedConductor, MaterialKind::Interface,
                               MaterialKind::ThinDielectric,  MaterialKind::Mix,
                               MaterialKind::DielectricDiffuseTransmission, MaterialKind::Principled};
    HostScene host;
    for (auto kind : kinds)
        host.materials.push_back(
            Material{.kind = kind, .color = {.6f, .7f, .8f}, .eta = {.2f, .5f, .9f}, .k = {3, 3, 3}, .roughness = .3f});
    auto &mix = host.materials[9];
    mix.first_material = 0;
    mix.second_material = 8;
    mix.mix_amount = .25f;
    host.materials[10].transmittance = {.2f, .4f, .6f};
    host.materials[11].principled.clearcoat = .35f;
    const auto materials = upload_scene_materials(device, host);
    const auto coefficients = require(materials.coefficients.download());
    for (unsigned i = 0; i != kinds.size(); ++i)
        check(coefficients[i].kind == material_tag(kinds[i]) && material_tag(kinds[i]) == (i < 10 ? i : i + 1),
              "stable uploaded MaterialKind tag");
    constexpr unsigned count = kinds.size() * 2, rows = 4;
    auto actual = device.create_buffer<float4>(count * rows), expected = device.create_buffer<float4>(count * rows);
    auto decoded = device.create_buffer<uint2>(count);
    Kernel1D kernel = [&](BufferWrite<float4> out, BufferWrite<float4> reference, BufferWrite<uint2> labels) {
        const auto i = dispatch_id().x, root = i / 2u;
        const auto draw = (cast<float>(i % 2u) + .25f) * .5f;
        auto surface = flat_surface(Float3{float3{0, 0, 1}});
        const auto leaf = sowilo::dsl::resolve_material(materials, root, surface, draw);
        const auto material = sowilo::dsl::material_parameters(materials, leaf, surface);
        labels.write(i, sowilo::dsl::make_uint2(leaf, material.kind));
        const auto wi = runes::dsl::normalize_safe(Float3{float3{.2f, .1f, 1.f}}, 1e-30f);
        auto store = [&](auto &target, const sowilo::dsl::Evaluation &evaluation, const sowilo::dsl::Scatter &scatter) {
            target.write(i * rows, sowilo::dsl::pack(evaluation.f, evaluation.pdf.value));
            target.write(i * rows + 1u, sowilo::dsl::pack(scatter.wi, scatter.pdf.value));
            target.write(i * rows + 2u, sowilo::dsl::pack(scatter.weight, scatter.eta));
            target.write(i * rows + 3u,
                         sowilo::dsl::make_float4(cast<float>(evaluation.pdf.measure), cast<float>(scatter.pdf.measure),
                                                  cast<float>(scatter.flags), 0.f));
        };
        store(out,
              sowilo::dsl::evaluate_bsdf(material, surface, wi, sowilo::dsl::TransportMode::Radiance,
                                         materials.bsdf_candidates),
              sowilo::dsl::sample_bsdf(material, surface, draw, Float{.3f}, Float{.7f},
                                       sowilo::dsl::TransportMode::Radiance, materials.bsdf_candidates));
        // Select the reference algorithm from the host fixture, independently of
        // the uploaded tag. Existing tests retain each algorithm's numeric oracle.
        auto direct = [&](MaterialKind kind) {
            using namespace sowilo::dsl;
            const auto mode = TransportMode::Radiance;
            const Float u{.3f}, v{.7f};
            Var<sowilo::Evaluation> evaluation{Float3{float3{}}, solid_angle_pdf(Float{0.f})};
            Var<sowilo::Scatter> scatter{null_scatter()};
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
            case MaterialKind::DiffuseTransmission:
                evaluation.store(evaluate_diffuse_transmission(material, surface, wi, mode));
                scatter.store(sample_diffuse_transmission(material, surface, draw, u, v, mode));
                break;
            case MaterialKind::DielectricDiffuseTransmission:
                evaluation.store(evaluate_dielectric_diffuse_transmission(material, surface, wi, mode));
                scatter.store(sample_dielectric_diffuse_transmission(material, surface, draw, u, v, mode));
                break;
            case MaterialKind::Principled:
                evaluation.store(evaluate_principled(material, surface, wi, mode));
                scatter.store(sample_principled(material, surface, draw, u, v, mode));
                break;
            case MaterialKind::ThinDielectric:
                scatter.store(sample_thin_dielectric(material, surface, draw));
                break;
            case MaterialKind::Interface:
            case MaterialKind::Mix:
            case MaterialKind::Layered:
            case MaterialKind::CoatedDiffuse:
            case MaterialKind::CoatedConductor:
                break;
            }
            store(reference, evaluation.load(), scatter.load());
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
    const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
    precision_dump(pipeline, optimize ? "dispatch-on" : "dispatch-off");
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
            for (unsigned lane = 0; lane != 4; ++lane) {
                const auto actual = a[i * rows + row][lane], expected = b[i * rows + row][lane];
                if (actual != expected && std::getenv("SOWILO_PRECISION_DUMP_DIR"))
                    std::cerr << "dispatch difference: case=" << i << " row=" << row << " lane=" << lane
                              << " actual_bits=" << std::bit_cast<std::uint32_t>(actual)
                              << " expected_bits=" << std::bit_cast<std::uint32_t>(expected) << '\n';
            }
    }
    for (unsigned i = 0; i < a.size(); ++i)
        for (unsigned lane = 0; lane < 4; ++lane)
            check(parity_value(a[i][lane], b[i][lane], (i % rows == 0 || i % rows == 2) && lane < 3),
                  "uploaded material BSDF dispatch: row=" + std::to_string(i) + " lane=" + std::to_string(lane));
}

void plastic_absorption_contract(Device &device) {
    unsigned parity_failures = 0;
    const auto bound = std::numeric_limits<float>::max() / 4'000'000.f;
    Material zero{.kind = MaterialKind::Plastic};
    zero.absorption = {-0.f, 0.f, -0.f};
    zero.thickness = bound;
    auto unsafe = zero;
    unsafe.thickness = std::nextafter(bound, INFINITY);
    auto overflow = zero;
    overflow.thickness = std::numeric_limits<float>::max();
    auto absorbing = zero;
    absorbing.thickness = .01f;
    absorbing.absorption[0] = std::numeric_limits<float>::denorm_min();

    for (unsigned mode = 0; mode < 3; ++mode) {
        HostScene host;
        zero.thickness = mode == 0 ? bound : .01f;
        host.materials = mode == 0   ? std::vector{zero}
                         : mode == 1 ? std::vector{absorbing, unsafe, overflow}
                                     : std::vector{zero, absorbing, unsafe, overflow};
        host.textures = {{.name = "plastic color", .value = {.2f, .5f, .8f}},
                         {.name = "plastic roughness", .value_type = TextureValue::Float, .value = {.12f, .12f, .12f}}};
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
        constexpr unsigned draws = 16, rows = 3;
        const auto count = static_cast<unsigned>(host.materials.size()) * draws;
        auto output = device.create_buffer<float4>(count * rows);
        auto reference_output = device.create_buffer<float4>(count * rows);
        Kernel1D kernel = [&](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            const auto id = dispatch_id().x;
            const auto draw = (cast<float>(id % draws) + .5f) / float(draws);
            Var<float> cosine = draw * draw;
            if_(id % draws == 0u, [&] { cosine.store(2e-8f); });
            auto surface = flat_surface(normalize_safe(make_float3(.2f, .1f, cosine.load()), 1e-30f));
            const auto leaf = resolve_material(materials, id / draws, surface, draw);
            const auto loaded = material_parameters(materials, leaf, surface);
            const auto m = loaded;
            const auto wi = normalize_safe(make_float3(.3f, .2f, cosine.load()), 1e-30f);
            const auto evaluation = evaluate_plastic(m, surface, wi);
            const auto sampled = sample_plastic(m, surface, draw, Float{.3f}, Float{.7f});
            const auto base = id * rows;
            out.write(base, pack(evaluation.f, evaluation.pdf.value));
            out.write(base + 1u, pack(sampled.wi, sampled.pdf.value));
            out.write(base + 2u, pack(sampled.weight, cast<float>(sampled.flags)));
        };
        CompilationDiagnostics report;
        auto compiled = device.compile(kernel, {.diagnostics = &report});
        if (!compiled) std::cerr << compiled.error().generated_source << '\n';
        const auto pipeline = require(std::move(compiled));
        const auto reference = require(device.compile(kernel, {.optimize_ir = false}));
        precision_dump(pipeline, "plastic-" + std::to_string(mode) + "-on");
        precision_dump(reference, "plastic-" + std::to_string(mode) + "-off");
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), count));
        require(commands.dispatch(reference(reference_output), count));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        const auto expected = require(reference_output.download());
        auto exponents = [](const auto &function) {
            return std::count_if(function.nodes.begin(), function.nodes.end(), [](const auto &node) {
                return node.kind == ir::NodeKind::intrinsic && node.intrinsic == runes::IntrinsicOp::exp;
            });
        };
        check(exponents(*reference.prepared_ir()) > 0, "generic plastic formula must retain absorption exponents");
        if (mode == 0)
            check(exponents(*pipeline.prepared_ir()) == 0, "immutable zero absorption must remove every exponent");
        else
            check(exponents(*pipeline.prepared_ir()) > 0,
                  "overflow or nonzero absorption must retain generic exponents");
        for (unsigned i = 0; i < count; ++i)
            for (unsigned row = 0; row < rows; ++row)
                for (unsigned c = 0; c < 4; ++c) {
                    const auto a = values[i * rows + row][c];
                    const auto b = expected[i * rows + row][c];
                    const auto message = "plastic absorption specialization: mode=" + std::to_string(mode) +
                                         " case=" + std::to_string(i) + " row=" + std::to_string(row) +
                                         " lane=" + std::to_string(c) +
                                         " actual_bits=" + std::to_string(std::bit_cast<std::uint32_t>(a)) +
                                         " expected_bits=" + std::to_string(std::bit_cast<std::uint32_t>(b));
                    if (!parity_value(a, b, (row == 0 || row == 2) && c < 3)) {
                        ++parity_failures;
                        std::cerr << message << '\n';
                    }
                }
    }
    check(parity_failures == 0,
          "plastic absorption specialization parity failed for " + std::to_string(parity_failures) + " fields");
}
void candidate_budget_contract(Device &device) {
    std::optional<std::size_t> zero_budget_nodes, recorded_nodes;
    for (const unsigned count : {1000u, 6000u}) {
        HostScene scene;
        scene.materials.assign(count, Material{.name = "matte", .color = {.2f, .4f, .8f}});
        scene.materials.back().color = {.6f, .3f, .1f};
        const auto resources = upload_scene_materials(device, scene);
        check(!resources.bsdf_candidates.unrestricted() && resources.bsdf_candidates.tags().size() == 1 &&
                  resources.bsdf_candidates.contains(material_tag(MaterialKind::Matte)) &&
                  !resources.bsdf_candidates.contains(material_tag(MaterialKind::Plastic)),
              "material implementation registry depends on instance count");
        const auto indices = require(device.create_buffer<unsigned>(std::array{0u, count - 1u}));
        auto output = device.create_buffer<float4>(6), reference = device.create_buffer<float4>(6);
        Kernel1D kernel = [resources](BufferRead<unsigned> ids, BufferWrite<float4> out, BufferWrite<float4> expected) {
            using namespace sowilo::dsl;
            const auto i = dispatch_id().x;
            auto surface = flat_surface(Float3{float3{0, 0, 1}});
            const auto material = material_parameters(resources, ids.read(i), surface);
            const auto wi = normalize_safe(Float3{float3{.2f, .1f, 1.f}}, 1e-30f);
            auto write = [&](auto &target, const sowilo::dsl::Evaluation &e, const sowilo::dsl::Scatter &s) {
                target.write(i * 3u, pack(e.f, e.pdf.value));
                target.write(i * 3u + 1u, pack(s.wi, s.pdf.value));
                target.write(i * 3u + 2u, pack(s.weight, s.eta));
            };
            write(out, evaluate_bsdf(material, surface, wi, TransportMode::Radiance, resources.bsdf_candidates),
                  sample_bsdf(material, surface, Float{.2f}, Float{.3f}, Float{.7f}, TransportMode::Radiance,
                              resources.bsdf_candidates));
            write(expected, evaluate_matte(material, surface, wi),
                  sample_matte(material, surface, Float{.3f}, Float{.7f}));
        };
        check(!kernel.build_error(), "registered material kernel did not record");
        const auto recorded = sowilo::test::inspect_kernel(kernel).preparation_diagnostics().recorded;
        check(
            recorded.functions == 3 && kernel.ast_function().calls.size() == 2 &&
                [&] {
                    std::size_t count = 0;
                    for (const auto &block : kernel.ast_function().blocks)
                        for (const auto &statement : block.statements)
                            count += statement.dispatch_selector != runes::ast::invalid_expr;
                    return count;
                }() == 2,
            "absent BSDF algorithms entered the recorded graph");
        if (recorded_nodes)
            check(*recorded_nodes == recorded.nodes, "instance count grew recorded BSDF implementations");
        recorded_nodes = recorded.nodes;
        for (const std::size_t budget : {std::size_t{0}, std::size_t{64 * 1024}}) {
            for (const bool optimized : {false, true}) {
                CompilationDiagnostics diagnostics;
                const auto pipeline = require(device.compile(kernel, {.fast_math = false,
                                                                      .optimize_ir = optimized,
                                                                      .immutable_fact_bytes = budget,
                                                                      .diagnostics = &diagnostics}));
                CommandEncoder commands;
                require(commands.dispatch(pipeline(indices, output, reference), 2u));
                require(require(device.submit(std::move(commands))).wait());
                const auto actual = require(output.download()), expected = require(reference.download());
                for (unsigned i = 0; i < actual.size(); ++i)
                    for (unsigned lane = 0; lane < 4; ++lane)
                        check(std::bit_cast<unsigned>(actual[i][lane]) == std::bit_cast<unsigned>(expected[i][lane]),
                              "registered BSDF changed strict evaluation or sampling bits");
                if (budget == 0 && optimized) {
                    check(diagnostics.preparation.optimizations.fact_bytes == 0,
                          "zero numeric fact budget was ignored");
                    const auto nodes = diagnostics.preparation.optimized.nodes;
                    if (zero_budget_nodes)
                        check(*zero_budget_nodes == nodes, "zero-budget prepared IR grew with material instance count");
                    zero_budget_nodes = nodes;
                }
                std::cout << "candidates: materials=" << count << " budget=" << budget << " optimize=" << optimized
                          << " functions=" << recorded.functions << " recorded=" << recorded.nodes
                          << " prepared=" << diagnostics.preparation.optimized.nodes << '\n';
            }
        }
    }
}
void principled_texture_contract(Device &device) {
    HostScene host;
    Material m{.name = "UV controls", .kind = MaterialKind::Principled};
    m.principled.thin = true;
    // Give every control a distinct ramp. A slot swap or a missing UV
    // dependency must change a measured value on at least one side.
    for (unsigned i = 0; i < m.principled_textures.size(); ++i) {
        const auto low = float(i + 1) / 32.f;
        const auto high = low + .5f;
        host.checkers.push_back({.even = {low, low, low}, .odd = {high, high, high}});
        host.textures.push_back({.name = principled_scalar_names[i], .value_type = TextureValue::Float,
                                 .operation = TextureOperation::Checker, .first = i});
        m.principled_textures[i] = FloatTextureRef{i};
    }
    host.materials.push_back(m);
    const auto materials = upload_scene_materials(device, host);
    auto output = device.create_buffer<float4>(6);
    Kernel1D values = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x;
        Var<sowilo::Surface> surface{flat_surface(Float3{float3{0, 0, 1}})};
        surface.uv = make_float2(.25f + cast<float>(i), Float{.25f});
        const auto pm = material_parameters(materials, UInt{0u}, surface.load());
        const auto pp = pm.principled;
        out.write(i * 3u, make_float4(pp.metallic, pp.specular_tint, pp.anisotropy, pp.clearcoat));
        out.write(i * 3u + 1u, make_float4(pp.clearcoat_gloss, pp.sheen, pp.sheen_tint, pp.specular_transmission));
        out.write(i * 3u + 2u, make_float4(pp.diffuse_transmission, pp.flatness, cast<float>(pp.thin), pm.alpha));
    };
    const auto pipeline = require(device.compile(values));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 2u));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    for (unsigned side = 0; side < 2; ++side) {
        for (unsigned i = 0; i < 10; ++i)
            near(result[3 * side + i / 4][i % 4], double(i + 1) / 32. + side * .5, principled_scalar_names[i]);
        near(result[3 * side + 2][2], 1., "principled thin flag");
    }
}

void principled_medium_contract(Device &device) {
    HostScene host;
    host.materials.push_back({.kind = MaterialKind::Principled});
    host.materials[0].principled.specular_transmission = 1.f;
    Mesh mesh;
    mesh.vertices = {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}};
    mesh.triangles = {{0, 1, 2}};
    host.meshes.push_back(std::move(mesh));
    host.media.resize(2);
    host.media[0].ior = 1.33f;
    host.media[1].ior = 1.1f;
    host.instances.push_back({.medium_interface = MediumInterface{0u, 1u}});
    const auto geometry = upload_geometry(device, host);
    const auto boundaries = require(geometry.instance_media.download());
    check(geometry.has_medium_interfaces && boundaries.size() == 1 && boundaries[0][0] == 1u &&
          boundaries[0][1] == 2u && boundaries[0][3] == 1u, "principled medium IDs survive native upload");
    near(std::bit_cast<float>(boundaries[0][2]), 1.33 / 1.1, "principled boundary IOR ratio");
    host.materials[0].principled.thin = true;
    rejects([&] { (void)upload_geometry(device, host); }, "thin principled surface cannot define medium boundaries");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        if (argc > 2 && std::string_view{argv[2]} == "glass_diffuse") {
            glass_diffuse_values(device);
            std::cout << checks << " glass and diffuse transmission checks passed\n";
            return 0;
        }
        if (argc > 2 && std::string_view{argv[2]} == "candidates") {
            candidate_budget_contract(device);
            return 0;
        }
        if (argc > 2 && std::string_view{argv[2]} == "dispatch") {
            material_dispatch_contract(device, argc <= 3 || std::string_view{argv[3]} != "off");
            return 0;
        }
        if (argc > 2 && std::string_view{argv[2]} == "plastic") {
            plastic_absorption_contract(device);
            std::cout << checks << " plastic compilation checks passed\n";
            return 0;
        }
        if (argc > 2 && std::string_view{argv[2]} == "spectral") {
            spectral_material_values(device);
            std::cout << checks << " spectral material checks passed\n";
            return 0;
        }
        host_validation(device);
        principled_medium_contract(device);
        principled_texture_contract(device);
        device_values(device);
        image_values(device);
        mip_values(device);
        anisotropic_images(device);
        transmission_values(device);
        glass_diffuse_values(device);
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
