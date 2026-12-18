#include "scene/build_materials.hpp"
#include "scene/scene.hpp"
#include "renderer/path_renderer.hpp"
#include "integrator/visibility.hpp"
#include "renderer/resources.hpp"
#include "scene/upload_geometry.hpp"
#include "surface/material_resources.hpp"
#include "geometry/mesh.hpp"
#include "integrator/direct_lighting.hpp"
#include "test_device.hpp"
#include "core/runes.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <string>

namespace {
using namespace runes;
using namespace sowilo;
using namespace sowilo::dsl;

void check(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
bool near(float actual, float expected, float tolerance) {
    return std::abs(actual - expected) <= tolerance * (1.f + std::abs(expected));
}
void near(Vec3 actual, Vec3 expected, float tolerance, const std::string &message) {
    check(finite(actual) && near(actual[0], expected[0], tolerance) && near(actual[1], expected[1], tolerance) &&
              near(actual[2], expected[2], tolerance),
          message + ": actual=" + std::to_string(actual[0]) + "," + std::to_string(actual[1]) + "," +
              std::to_string(actual[2]));
}
Vec3 average(const Film &film) {
    Vec3 sum{};
    for (std::size_t i = 0; i != film.sums().size(); ++i) sum = sum + film.average(i);
    return sum / static_cast<float>(film.sums().size());
}
Mesh quad_with_uvs(Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
    auto mesh = make_quad_mesh(a, b, c, d);
    const std::array<Vec2, 4> uv{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
    for (unsigned i = 0; i < 4; ++i) {
        mesh.vertices[i].uv = uv[i];
        mesh.vertices[i].has_uv = true;
    }
    return mesh;
}
HostScene base_scene() {
    HostScene scene;
    scene.camera = {{0, 0, 2}, {0, 0, 0}, {0, 1, 0}, 30.f};
    scene.meshes.push_back(quad_with_uvs({-100, -100, 0}, {100, -100, 0}, {100, 100, 0}, {-100, 100, 0}));
    scene.materials.push_back(Material{.name = "black", .kind = MaterialKind::Matte, .color = {0, 0, 0}});
    scene.instances.push_back(Instance{.name = "quad", .mesh_index = 0, .material_index = 0});
    Environment environment;
    environment.image = {1, 1, {{1.f, 1.f, 1.f}}};
    scene.environment = std::move(environment);
    return scene;
}
std::uint32_t constant_alpha(HostScene &scene, float coverage, const char *name) {
    scene.textures.push_back(TextureNode{.name = name,
                                         .value_type = TextureValue::Float,
                                         .operation = TextureOperation::Constant,
                                         .value = {coverage, coverage, coverage}});
    return static_cast<std::uint32_t>(scene.textures.size() - 1);
}
Vec3 render_mean(runes::Device &device, const HostScene &host, unsigned depth, unsigned spp) {
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{23, depth};
    const auto resources = prepare_render_resources(device, host, settings);
    auto integrator = PathRenderer{device, scene, resources, 16, 16, settings};
    (void)integrator.render_batch(spp);
    return average(integrator.film());
}

void opaque_equivalence(runes::Device &device) {
    near(render_mean(device, base_scene(), 0, 256), {}, .01f, "plain black quad must absorb every camera ray");
    auto host = base_scene();
    host.materials[0].alpha_texture = FloatTextureRef{constant_alpha(host, 1.f, "opaque")};
    near(render_mean(device, host, 0, 256), {}, .01f, "constant alpha=1 must keep every candidate");
    std::cout << "opaque constant-alpha equivalence passed\n";
}
void coverage_statistics(runes::Device &device) {
    for (const float coverage : {0.25f, 0.75f}) {
        auto host = base_scene();
        host.materials[0].alpha_texture = FloatTextureRef{constant_alpha(host, coverage, "coverage")};
        const float open = 1.f - coverage;
        near(render_mean(device, host, 0, 512), {open, open, open}, .02f,
             "stochastic coverage " + std::to_string(coverage));
    }
    std::cout << "cutout coverage statistics passed\n";
}
void image_alpha_coverage(runes::Device &device) {
    auto host = base_scene();
    ImageTexture image;
    image.name = "coverage";
    image.image = {2, 2, {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};
    image.alpha = {0.25f, 0.5f, 0.75f, 1.f};
    host.images.push_back(std::move(image));
    host.textures.push_back(TextureNode{.name = "alpha",
                                        .value_type = TextureValue::Float,
                                        .operation = TextureOperation::Image,
                                        .first = 0,
                                        .channel = 4});
    host.materials[0].alpha_texture = FloatTextureRef{0};
    near(render_mean(device, host, 0, 512), {0.375f, 0.375f, 0.375f}, .03f, "image alpha plane coverage");
    std::cout << "image alpha channel coverage passed\n";
}
void passthrough_retries(runes::Device &device) {
    auto host = base_scene();
    host.materials[0].alpha_texture = FloatTextureRef{constant_alpha(host, 0.f, "open")};
    host.materials.push_back(Material{.name = "emitter-slab", .kind = MaterialKind::Matte, .color = {0, 0, 0}});
    host.emitters.push_back({"back", {1, 0, 0}, true});
    host.instances[0] = Instance{.name = "back", .mesh_index = 0, .material_index = 1, .emitter_index = 0u};
    host.meshes.push_back(quad_with_uvs({-100, -100, .5f}, {100, -100, .5f}, {100, 100, .5f}, {-100, 100, .5f}));
    host.instances.push_back(Instance{.name = "front", .mesh_index = 1, .material_index = 0});
    near(render_mean(device, host, 0, 256), {1, 0, 0}, .02f, "rejected cutout must advance to the next candidate");
    std::cout << "cutout retry pass-through passed\n";
}
void ownership_override(runes::Device &device) {
    auto host = base_scene();
    host.materials[0].alpha_texture = FloatTextureRef{constant_alpha(host, 0.f, "open")};
    host.instances[0].alpha_texture = FloatTextureRef{constant_alpha(host, 1.f, "shut")};
    near(render_mean(device, host, 0, 256), {}, .01f, "instance override alpha=1 must win over material alpha=0");

    host = base_scene();
    host.materials[0].alpha_texture = FloatTextureRef{constant_alpha(host, 1.f, "shut")};
    host.instances[0].alpha_texture = FloatTextureRef{constant_alpha(host, 0.f, "open")};
    near(render_mean(device, host, 0, 256), {1, 1, 1}, .01f,
         "instance override alpha=0 must win over material alpha=1");

    host = base_scene();
    host.materials[0].alpha_texture = FloatTextureRef{constant_alpha(host, 0.f, "open")};
    near(render_mean(device, host, 0, 256), {1, 1, 1}, .01f,
         "material alpha=0 without override must see the environment");
    std::cout << "material vs instance alpha ownership passed\n";
}
void shadow_cutouts(runes::Device &device) {
    auto build = [&](bool occluder) {
        auto host = base_scene();
        host.materials[0] = Material{.name = "white", .kind = MaterialKind::Matte, .color = {1, 1, 1}};
        host.materials.push_back(
            Material{.name = "blocker",
                     .kind = MaterialKind::Matte,
                     .color = {0, 0, 0},
                     .alpha_texture = FloatTextureRef{constant_alpha(host, 0.5f, "occluder-coverage")}});
        // The overhead light stays clear of any cutout program of its own.
        host.materials.push_back(Material{.name = "emitter-slab", .kind = MaterialKind::Matte, .color = {0, 0, 0}});
        host.meshes.push_back(make_quad_mesh({-100, -100, 3}, {100, -100, 3}, {100, 100, 3}, {-100, 100, 3}));
        host.emitters.push_back({"overhead", {1, 1, 1}, true});
        host.instances.push_back(Instance{.name = "light", .mesh_index = 1, .material_index = 2, .emitter_index = 0u});
        if (occluder) {
            host.meshes.push_back(quad_with_uvs({-100, -100, 1}, {100, -100, 1}, {100, 100, 1}, {-100, 100, 1}));
            host.instances.push_back(Instance{.name = "occluder", .mesh_index = 2, .material_index = 1});
        }
        return host;
    };
    const auto reference = render_mean(device, build(false), 1, 1024);
    check(finite(reference) && reference[0] > 0.05f, "overhead-light reference must be lit");
    const Vec3 scaled{reference[0] * .25f, reference[1] * .25f, reference[2] * .25f};
    near(render_mean(device, build(true), 1, 1024), scaled, .08f,
         "independent primary/shadow cutout draws must attenuate by coverage squared");
    std::cout << "shadow cutout statistics passed\n";
}
void visibility_edges(runes::Device &device) {
    auto host = base_scene();
    // Keep intersection rounding below the narrow backing gap. Large triangles
    // add native traversal error unrelated to the one-ULP retry under test.
    host.meshes[0] = quad_with_uvs({-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0});
    host.materials[0].alpha_texture = FloatTextureRef{constant_alpha(host, 0.f, "open")};
    auto verify = [&](float end, std::uint32_t expected, float origin_z = 2.f) {
        const auto scene = upload_scene(device, host);
        const auto materials = upload_scene_materials(device, host);
        auto output = device.create_buffer<uint2>(32);
        // This seed makes the first PCG draw exactly zero: alpha=0 must still
        // reject it. The remaining lanes exercise ordinary seeds.
        check(sampling::pcg_hash(449710063u) == 0u, "zero-draw test seed");
        Kernel1D kernel = [scene, materials, end, origin_z](BufferWrite<uint2> out) {
            const auto i = dispatch_id().x;
            Var<std::uint32_t> seed = i;
            if_(i == 0u, [&] { seed.store(449710063u); });
            const Ray ray{Float3{float3{0, 0, origin_z}}, Float3{float3{0, 0, -1}}, Float{0.f}, Float{end}};
            const auto hit = trace_accepted(scene, materials, ray, Float{0.f}, Float{0.f}, seed.load());
            Var<std::uint32_t> instance = ~0u;
            if_(hit.hit, [&] { instance.store(hit.instance_index); });
            const auto open = unoccluded(scene, materials, ray, Float{0.f}, Float{0.f}, seed.load());
            out.write(i, make_uint2(instance.load(), cast<std::uint32_t>(open)));
        };
        const auto pipeline = check_runes(device.compile(kernel));
        CommandEncoder commands;
        check_runes(commands.dispatch(pipeline(output), 32u));
        check_runes(check_runes(device.submit(std::move(commands))).wait());
        for (const auto value : check_runes(output.download())) {
            check(value[0] == expected, "cutout traversal must preserve the first opaque hit: instances=" +
                                            std::to_string(host.instances.size()) + " expected=" +
                                            std::to_string(expected) + " actual=" + std::to_string(value[0]));
            check(value[1] == (expected == ~0u ? 1u : 0u), "primary and shadow cutout endpoints agree");
        }
    };
    verify(2.f, ~0u);      // Rejection at t_max terminates without tracing an invalid interval.
    verify(2.f, ~0u, 0.f); // A camera exactly on a transparent face must make forward progress.
    for (unsigned i = 1; i < 17; ++i) {
        Instance layer{.name = "transparent layer", .mesh_index = 0, .material_index = 0};
        layer.object_to_world(2, 3) = .05f * i;
        layer.world_to_object = inverse_affine(layer.object_to_world);
        host.instances.push_back(layer);
    }
    verify(4.f, ~0u); // No arbitrary cap may turn a stack of transparent layers opaque.
    host.materials.push_back(Material{.name = "opaque"});
    Instance back{.name = "close backing", .mesh_index = 0, .material_index = 1};
    back.object_to_world(2, 3) = -5e-7f;
    back.world_to_object = inverse_affine(back.object_to_world);
    host.instances.push_back(back);
    verify(4.f, 17u); // A relative epsilon would skip this nearby opaque surface.
}
void shadow_footprints(runes::Device &device) {
    auto host = base_scene();
    host.meshes[0] = quad_with_uvs({-.5f, -.5f, 0}, {.5f, -.5f, 0}, {.5f, .5f, 0}, {-.5f, .5f, 0});
    ImageTexture image;
    image.name = "coverage grid";
    image.image = {4, 4, std::vector<Vec3>(16)};
    for (const float value : {0, 0, 1, 1, 0, 9, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0}) image.alpha.push_back(value / 15.f);
    host.images.push_back(image);
    host.textures.push_back(TextureNode{.name = "alpha",
                                        .value_type = TextureValue::Float,
                                        .operation = TextureOperation::Image,
                                        .first = 0,
                                        .channel = 4});
    host.materials[0].alpha_texture = FloatTextureRef{0};
    const auto scene = upload_scene(device, host);
    const auto materials = upload_scene_materials(device, host);
    auto output = device.create_buffer<float>(2);
    Kernel1D kernel = [scene, materials](BufferWrite<float> out) {
        const auto i = dispatch_id().x;
        Var<float> length = 1.f;
        if_(i == 1u, [&] { length.store(10.f); });
        const Ray ray{Float3{float3{-.125f, .125f, 2}}, make_float3(0.f, 0.f, -length.load()), Float{0.f}, Float{10.f}};
        const auto hit = scene.accel->trace_closest(ray);
        out.write(i, cutout_coverage(scene, materials, hit, Float{0.f}, Float{.25f}, ray));
    };
    const auto pipeline = check_runes(device.compile(kernel));
    CommandEncoder commands;
    check_runes(commands.dispatch(pipeline(output), 2u));
    check_runes(check_runes(device.submit(std::move(commands))).wait());
    const auto actual = check_runes(output.download());
    for (const auto value : actual)
        check(std::abs(value - .109375f) <= 5e-6f, "coverage footprint must be invariant to ray parameterization");
}
void oblique_coverage(runes::Device &device) {
    auto host = base_scene();
    host.meshes[0] = quad_with_uvs({-.5f, -.5f, 0}, {.5f, -.5f, 0}, {.5f, .5f, 0}, {-.5f, .5f, 0});
    host.emitters.push_back({"striped emitter", {1, 1, 1}, true});
    host.instances[0].emitter_index = 0;
    ImageTexture image;
    image.name = "horizontal bands";
    image.image = {8, 8, std::vector<Vec3>(64)};
    image.max_anisotropy = 8;
    for (unsigned row = 0; row < 8; ++row) image.alpha.insert(image.alpha.end(), 8, row % 2 ? .25f : .75f);
    host.images.push_back(image);
    host.textures.push_back(TextureNode{.name = "coverage",
                                        .value_type = TextureValue::Float,
                                        .operation = TextureOperation::Image,
                                        .first = 0,
                                        .channel = 4});
    host.instances[0].alpha_texture = FloatTextureRef{0};
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, {});
    auto output = device.create_buffer<float3>(4);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        const auto id = dispatch_id().x;
        // One texel across, two along the projected ray. Rotate that axis
        // and vary the parameterization of the shadow ray independently.
        Var wi = float3{.8660254f, 0.f, -.5f};
        $if((id & 1u) != 0u) { wi = float3{0.f, .8660254f, -.5f}; };
        const auto origin = Float3{float3{-.1875f, .1875f, 0}} - wi * 2.f;
        const Ray ray{origin, wi * (1.f + cast<float>(id / 2u) * 6.f), 0.f, 10.f};
        const auto hit = scene.accel->trace_closest(ray);
        const auto surface = triangle_surface(scene, hit, -wi, .125f);
        const auto shaded = image_sample(resources.materials.textures.images, 0u, surface.uv, surface.footprint_u,
                                         surface.footprint_v, surface.uv_metric)
                                .w;
        const auto shadow = cutout_coverage(scene, resources.materials, hit, .025f, .05f, ray);
        DirectLightSample light;
        light.endpoint = hit;
        light.endpoint.t = 2.f;
        light.wi = wi;
        light.radiance = float3{1, 1, 1};
        apply_emitter_coverage(scene, resources, light, origin, .025f, .05f, nullptr);
        out.write(id, make_float3(shaded, shadow, light.radiance.x));
    };
    const auto pipeline = check_runes(device.compile(kernel));
    CommandEncoder commands;
    check_runes(commands.dispatch(pipeline(output), 4u));
    check_runes(check_runes(device.submit(std::move(commands))).wait());
    const auto actual = check_runes(output.download());
    for (unsigned i = 0; i < 4; ++i) {
        const float expected = i % 2 ? .5f : .75f;
        near(actual[i], {expected, expected, expected}, 2e-5f, "shading, shadow and emitter footprints");
    }
}

void cutout_emitters(runes::Device &device) {
    auto host = base_scene();
    host.environment.reset();
    host.emitters.push_back({"cutout light", {2, .8f, 1}, true});
    host.instances[0].emitter_index = 0;
    host.materials[0].alpha_texture = FloatTextureRef{constant_alpha(host, .25f, "emitter coverage")};
    near(render_mean(device, host, 0, 1024), {.5f, .2f, .25f}, .008f,
         "accepted emitter hits apply coverage once, not twice");
    host.instances[0].alpha_texture = FloatTextureRef{constant_alpha(host, 0.f, "invisible light")};
    near(render_mean(device, host, 0, 64), {}, 0.f, "instance alpha overrides emitter material coverage");

    host = base_scene();
    host.environment.reset();
    host.camera.fov_degrees = 1.f;
    host.materials[0].color = {.7f, .5f, .3f};
    host.meshes.push_back(quad_with_uvs({-1, -1, 4}, {1, -1, 4}, {1, 1, 4}, {-1, 1, 4}));
    host.materials.push_back(Material{.name = "black light", .color = {}});
    host.emitters.push_back({"light", {1, 1, 1}, true});
    host.instances.push_back(Instance{.name = "light", .mesh_index = 1, .material_index = 1, .emitter_index = 0});
    const auto reference = render_mean(device, host, 1, 2048);
    host.emitters[0].radiance = {4, 4, 4};
    ImageTexture image;
    image.name = "central opening";
    image.image = {4, 4, std::vector<Vec3>(16)};
    image.alpha = {0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0};
    host.images.push_back(image);
    host.textures.push_back(TextureNode{.name = "light mask",
                                        .value_type = TextureValue::Float,
                                        .operation = TextureOperation::Image,
                                        .first = 0,
                                        .channel = 4});
    host.instances[1].alpha_texture = FloatTextureRef{0};
    near(render_mean(device, host, 1, 2048), reference, .0015f,
         "NEE and BSDF emitter hits share filtered coverage and complementary MIS weights");

    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, RenderSettings{});
    auto output = device.create_buffer<float3>(2);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        const auto id = dispatch_id().x;
        const auto sample = sample_area(resources.lights.area, scene, id, Float{.36f}, Float{.7f});
        const Float3 origin = float3{0, 0, 2};
        const auto delta = sample.position.load() - origin;
        const auto distance = sqrt(dot(delta, delta));
        const Ray ray{origin, scale(delta, 1.f / distance), Float{0.f}, Float{10.f}};
        const auto hit = scene.accel->trace_closest(ray);
        HitState endpoint{sample.hit.load()};
        endpoint.t.store(distance);
        const auto a = cutout_coverage(scene, resources.materials, endpoint.load(), Float{0.f}, Float{.1f}, ray);
        const auto b = cutout_coverage(scene, resources.materials, hit, Float{0.f}, Float{.1f}, ray);
        out.write(id, make_float3(a, b, cast<float>(hit.hit)));
    };
    const auto pipeline = check_runes(device.compile(kernel));
    CommandEncoder commands;
    check_runes(commands.dispatch(pipeline(output), 2u));
    check_runes(check_runes(device.submit(std::move(commands))).wait());
    for (const auto v : check_runes(output.download()))
        check(v[2] == 1 && std::abs(v[0] - v[1]) < 2e-5f, "sampled emitter barycentrics match traced coverage");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        check(device.capabilities().ray_tracing, "alpha visibility tests require hardware ray queries");
        opaque_equivalence(device);
        coverage_statistics(device);
        image_alpha_coverage(device);
        passthrough_retries(device);
        ownership_override(device);
        shadow_cutouts(device);
        visibility_edges(device);
        shadow_footprints(device);
        oblique_coverage(device);
        cutout_emitters(device);
        std::cout << "alpha visibility tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
