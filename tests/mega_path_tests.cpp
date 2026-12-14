#include "geometry/mesh.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "film_snapshot.hpp"
#include "renderer/path_renderer.hpp"
#include "integrator/shadow_diagnostic.hpp"
#include "geometry/boundary.hpp"
#include "geometry/ray_offset.hpp"
#include "core/runes.hpp"
#include "camera/perspective.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include "light/environment_sampling.hpp"
#include "integrator/path_samples.hpp"
#include "integrator/path_tracing.hpp"
#include "renderer/resources.hpp"
#include "test_device.hpp"
#include <thread>

#include <cmath>
#include <chrono>
#include <iostream>
#include <limits>
#include <string>

#ifndef SOWILO_SOURCE_DIR
#error SOWILO_SOURCE_DIR must identify the Sowilo source directory
#endif

namespace {
using namespace sowilo;
void check(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
template <typename F> void rejects(F &&f, const std::string &message) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, message);
}
void near(Vec3 actual, Vec3 expected, float tolerance, const std::string &message) {
    check(finite(actual) && std::abs(actual[0] - expected[0]) <= tolerance * (1.f + expected[0]) &&
              std::abs(actual[1] - expected[1]) <= tolerance * (1.f + expected[1]) &&
              std::abs(actual[2] - expected[2]) <= tolerance * (1.f + expected[2]),
          message + ": actual=" + std::to_string(actual[0]) + "," + std::to_string(actual[1]) + "," +
              std::to_string(actual[2]));
}
Vec3 average(const Film &film) {
    Vec3 sum{};
    for (std::size_t i = 0; i != film.sums().size(); ++i) sum = sum + film.average(i);
    return sum / static_cast<float>(film.sums().size());
}
void same(const Film &a, const Film &b) {
    check(a.samples_per_pixel() == b.samples_per_pixel() && a.sums().size() == b.sums().size(),
          "film metadata differs");
    for (std::size_t i = 0; i != a.sums().size(); ++i) {
        const auto x = a.sums()[i], y = b.sums()[i];
        check(x[0] == y[0] && x[1] == y[1] && x[2] == y[2],
              "batch or threadgroup changed FP32 sample order at pixel " + std::to_string(i));
        const auto low_x = a.residual(i), low_y = b.residual(i);
        check(low_x[0] == low_y[0] && low_x[1] == low_y[1] && low_x[2] == low_y[2],
              "batch, replay or view discarded Film compensation at pixel " + std::to_string(i));
        const auto avg_x = a.average(i), avg_y = b.average(i);
        check(avg_x[0] == avg_y[0] && avg_x[1] == avg_y[1] && avg_x[2] == avg_y[2],
              "batch or view changed resolved Film at pixel " + std::to_string(i));
    }
}
HostScene environment_plane() {
    HostScene scene;
    scene.camera = {{0, 0, 2}, {0, 0, 0}, {0, 1, 0}, 30.f};
    scene.meshes.push_back(make_quad_mesh({-100, -100, 0}, {100, -100, 0}, {100, 100, 0}, {-100, 100, 0}));
    scene.materials.push_back(Material{.name = "matte", .kind = MaterialKind::Matte, .color = {.4f, .6f, .8f}});
    scene.instances.push_back(Instance{.name = "plane", .mesh_index = 0, .material_index = 0});
    Environment environment;
    environment.image = {1, 1, {{1.f, 2.f, .5f}}};
    scene.environment = std::move(environment);
    return scene;
}
PathRenderer make_integrator(const runes::Device &device, const HostScene &host, const GeometryResources &scene,
                             unsigned width, unsigned height, const RenderSettings &settings,
                             runes::ThreadgroupSize group = {8, 8, 1}) {
    const auto resources = prepare_render_resources(device, host, settings);
    const PreparationObserver observer = [&](std::string_view phase, std::optional<double> ms, bool) {
        if (settings.aovs) {
            std::cout << "AOV " << settings.aovs << ' ' << phase;
            if (ms)
                std::cout << ' ' << *ms << " ms";
            else
                std::cout << " started";
            std::cout << std::endl;
        }
    };
    return PathRenderer{device, scene, resources, width, height, settings, observer, group};
}
PathRenderer make_integrator(const runes::Device &device, const HostScene &host, const GeometryResources &scene,
                             unsigned width, unsigned height, std::uint64_t seed, unsigned depth) {
    return make_integrator(device, host, scene, width, height, RenderSettings{seed, depth});
}
void scene_program_reuse(runes::Device &device) {
    // Disjoint quads make a stale camera or acceleration structure produce a miss.
    // Both scenes use the same material and light code with different coefficients.
    const auto make = [&](bool second, runes::ThreadgroupSize group = {8, 8, 1}) {
        auto host = environment_plane();
        host.environment.reset();
        const float x = second ? 5.f : 0.f;
        // B also tilts the plane so a stale normal AOV is independently observable.
        const float z = second ? .25f : 0.f;
        host.meshes[0] = make_quad_mesh({x - 2, -2, -z}, {x + 2, -2, z}, {x + 2, 2, z}, {x - 2, 2, -z});
        host.camera.position = {x, 0, 2};
        host.camera.target = {x, 0, 0};
        host.camera.shutter_open = second ? .25f : 0.f;
        host.camera.shutter_close = second ? .75f : 1.f;
        host.camera.velocity = {second ? -.25f : .125f, 0, 0};
        host.materials[0].color = second ? Vec3{.2f, .8f, .3f} : Vec3{.8f, .2f, .3f};
        host.lights.push_back({.kind = AnalyticLightKind::Point,
                               .position = {x + .25f, 0, 2},
                               .intensity = second ? Vec3{2, 8, 4} : Vec3{8, 2, 4}});
        const auto geometry = upload_scene(device, host);
        const RenderSettings settings{.seed = 0xbacf0123u, .depth = 1, .aovs = aov_bit(Aov::Ng),
                                      .volume_statistics = true};
        return make_integrator(device, host, geometry, second ? 13u : 5u, second ? 7u : 3u, settings, group);
    };
    const auto check_hit = [](const PathRenderer &renderer) {
        const auto &record = renderer.recording_diagnostics();
        const auto &compile = renderer.compilation_diagnostics();
        check(compile.program_cache_hit == true, "compatible scene did not reuse the recorded program");
        check(record.recording_ms == 0 && record.record_validation_ms == 0 && renderer.compile_ms() == 0 &&
                  compile.backend_lowering_ms == 0 && !compile.native_pipeline_creation_ms &&
                  !compile.spirv_codegen_and_validation_ms,
              "program cache hit reported old recording, validation or compilation work");
    };
    auto a = make(false);
    (void)a.render_batch(4);
    const auto first = a.film();
    const auto first_normal = a.aov(Aov::Ng);
    auto b = make(true);
    check_hit(b);
    (void)b.render_batch(4);
    const auto second = b.film();
    const auto second_normal = b.aov(Aov::Ng);
    check(std::abs(average(first_normal)[0] - average(second_normal)[0]) > .02f,
          "scene rebind retained the previous normal AOV");
    check(average(first)[0] > average(first)[1] && average(second)[1] > average(second)[0],
          "scene rebind did not change the visible light and material");
    auto again = make(false);
    check_hit(again);
    (void)again.render_batch(4);
    same(first, again.film());
    same(first, a.film());
    same(first_normal, again.aov(Aov::Ng));
    same(first_normal, a.aov(Aov::Ng));
    // A distinct block size forces a new program recorded directly from scene B.
    auto reference = make(true, {4, 4, 1});
    check(reference.compilation_diagnostics().program_cache_hit == false,
          "reference unexpectedly reused a program with another block size");
    (void)reference.render_batch(4);
    same(second, reference.film());
    same(second_normal, reference.aov(Aov::Ng));

    // A detached output group remains usable even after the producer renders
    // into a different grid, including residuals and optional diagnostic planes.
    const auto published = b.film_view();
    auto retired = b.rebind_outputs(b.make_outputs(5, 3));
    check_hit(b);
    check(retired && !b.completed_spp() && published.valid(), "fresh output publication lost the previous group");
    (void)b.render_batch(1);
    check(b.film().width() == 5 && b.aov(Aov::Ng).samples_per_pixel() == 1,
          "rebinding did not reset dimensions and accumulation together");
    same(second, published.download());
    same(second, retired->film());
    same(second_normal, retired->aov(Aov::Ng));
    check(!retired->numerical_failure_pixels() && !retired->volume_statistics().queries.intervals,
          "empty-volume diagnostics were lost");
    auto small = b.rebind_outputs(b.make_outputs(13, 7));
    check_hit(b);
    (void)b.render_batch(4);
    same(second, b.film());
    same(second_normal, b.aov(Aov::Ng));
    check(small && small->aov(Aov::Ng).width() == 5, "retired AOV changed size");
}
void analytic_paths(runes::Device &device) {
    for (auto kind : {AnalyticLightKind::Point, AnalyticLightKind::Spot, AnalyticLightKind::Directional}) {
        auto host = environment_plane();
        host.environment.reset();
        host.camera.fov_degrees = .01f;
        host.lights.push_back({.kind = kind, .position = {0, 0, 2}, .direction = {0, 0, -1}, .intensity = {4, 8, 2}});
        const auto scene = upload_scene(device, host);
        auto integrator = make_integrator(device, host, scene, 1, 1, RenderSettings{.depth = 1});
        (void)integrator.render_batch(8);
        const float scale = (kind == AnalyticLightKind::Directional ? 1.f : .25f) / std::acos(-1.f);
        near(average(integrator.film()), Vec3{.4f, .6f, .8f} * Vec3{4, 8, 2} * scale, 1e-5f,
             "analytic Lambertian lighting");
    }
}
void linked_light_paths(runes::Device &device) {
    auto probe = [&](const HostScene &host, unsigned depth) {
        const auto scene = upload_scene(device, host);
        auto integrator = make_integrator(device, host, scene, 1, 1, RenderSettings{.depth = depth});
        (void)integrator.render_batch(4);
        return average(integrator.film());
    };
    auto host = environment_plane();
    host.environment.reset();
    host.camera.fov_degrees = .001f;
    host.lights.push_back({.position = {0, 0, 2}, .intensity = {4, 8, 2}, .light_link_mask = 1u});
    for (auto mask : {0u, 1u, 2u}) {
        host.instances[0].light_link_mask = mask;
        const Vec3 expected = mask == 1u ? Vec3{.4f, 1.2f, .4f} / std::acos(-1.f) : Vec3{};
        near(probe(host, 1), expected, 1e-5f, "direct path retains receiver membership");
    }
    host.lights.clear();
    host.materials[0] = Material{.name = "mirror", .kind = MaterialKind::Conductor,
        .eta = {1, 1, 1}, .k = {2, 2, 2}, .roughness = 0.f};
    host.materials.push_back({.name = "null boundary", .kind = MaterialKind::Interface});
    host.emitters.push_back({.name = "linked ceiling", .radiance = {2, 4, 1},
                            .double_sided = true, .light_link_mask = 1u});
    host.meshes.push_back(make_quad_mesh({-100, -100, 3}, {100, -100, 3}, {100, 100, 3}, {-100, 100, 3}));
    host.instances.push_back({.name = "ceiling", .mesh_index = 1, .emitter_index = 0u});
    host.meshes.push_back(make_quad_mesh({-100, -100, 2.5f}, {100, -100, 2.5f},
                                       {100, 100, 2.5f}, {-100, 100, 2.5f}));
    host.instances.push_back({.name = "transparent boundary", .mesh_index = 2, .material_index = 1,
                              .medium_interface = MediumInterface{~0u, ~0u}, .light_link_mask = 2u});
    for (auto mask : {0u, 1u, 2u}) {
        host.instances[0].light_link_mask = mask;
        near(probe(host, 1), mask == 1u ? Vec3{1, 2, .5f} : Vec3{}, 1e-5f,
             "reflection and null boundary retain the last scattering receiver");
    }
    host.camera.target = {0, 0, 3};
    near(probe(host, 0), {2, 4, 1}, 1e-5f, "camera sees linked emission through null boundaries");
    host.instances[1].camera_visible = false;
    near(probe(host, 0), {}, 1e-5f, "camera-invisible source is skipped through null boundaries");
    host.camera.target = {0, 0, 0};
    host.instances[0].light_link_mask = 1u;
    near(probe(host, 1), {1, 2, .5f}, 1e-5f, "camera-invisible source remains visible in reflection");
}

void motion_paths(runes::Device &device) {
    auto host = environment_plane();
    host.environment.reset();
    host.camera.position = {1, 0, 2};
    host.camera.target = {1, 0, 0};
    host.camera.fov_degrees = .001f;
    host.camera.shutter_close = 1;
    host.meshes[0] = make_quad_mesh({-.25f, -1, 0}, {.25f, -1, 0}, {.25f, 1, 0}, {-.25f, 1, 0});
    host.instances[0].velocity = {2, 0, 0};
    host.instances[0].emitter_index = 0u;
    host.emitters.push_back({"moving", {4, 2, 1}, false});
    const auto scene = upload_scene(device, host);
    auto whole = make_integrator(device, host, scene, 1, 1, RenderSettings{.seed = 731, .depth = 0});
    (void)whole.render_batch(16384);
    near(average(whole.film()), {1, .5f, .25f}, .025f, "continuous shutter exposure of translating emitter");
    auto split = make_integrator(device, host, scene, 1, 1, RenderSettings{.seed = 731, .depth = 0});
    (void)split.render_batch(7000);
    (void)split.render_batch(9384);
    same(whole.film(), split.film());
    host.camera.shutter_open = .5f;
    host.camera.shutter_close = .5f;
    auto frozen = make_integrator(device, host, scene, 1, 1, RenderSettings{.depth = 0});
    (void)frozen.render_batch(8);
    near(average(frozen.film()), {4, 2, 1}, 1e-6f, "zero shutter interval freezes moving geometry");
    host.camera.shutter_open = 0;
    host.camera.shutter_close = 1;
    host.camera.velocity = {-2, 0, 0};
    host.instances[0].velocity = {};
    const auto static_scene = upload_scene(device, host);
    auto camera = make_integrator(device, host, static_scene, 1, 1, RenderSettings{.seed = 731, .depth = 0});
    (void)camera.render_batch(16384);
    same(whole.film(), camera.film());
}
void mixed_paths(runes::Device &device) {
    auto host = environment_plane();
    host.environment.reset();
    host.lights.push_back({.kind = AnalyticLightKind::Directional, .direction = {0, 0, -1}, .intensity = {1, 1, 1}});
    host.materials[0].color = {1, 0, 0};
    host.materials.push_back(Material{.color = {0, 0, 1}});
    Material mix{.kind = MaterialKind::Mix};
    mix.second_material = 1;
    mix.mix_amount = .25f;
    host.materials.push_back(mix);
    host.instances[0].material_index = 2;
    const auto scene = upload_scene(device, host);
    auto integrator = make_integrator(device, host, scene, 1, 1, RenderSettings{.depth = 1});
    (void)integrator.render_batch(8192);
    near(average(integrator.film()), Vec3{.75f, 0, .25f} / std::acos(-1.f), .01f,
         "mixed materials shade with their coefficients");
}
void layered_paths(runes::Device &device) {
    auto host = environment_plane();
    host.camera.fov_degrees = .001f;
    host.environment->image = {1, 1, {{1, 1, 1}}};
    host.materials[0] =
        Material{.kind = MaterialKind::DiffuseTransmission, .color = {.2f, .4f, .6f}, .transmittance = {.5f, .3f, .1f}};
    host.materials.push_back(Material{.kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.f});
    Material layered{.kind = MaterialKind::Layered};
    layered.interfaces = {1, 0};
    layered.slabs.resize(1);
    host.materials.push_back(layered);
    // Exercise a root Mix containing the stack as well as a leaf.
    host.materials.push_back(Material{.kind = MaterialKind::Mix, .first_material = 0, .second_material = 2});
    host.instances[0].material_index = 3;
    auto render = [&](std::uint64_t seed, unsigned spp) {
        const auto geometry = upload_scene(device, host);
        auto integrator = make_integrator(device, host, geometry, 4, 4, RenderSettings{.seed = seed, .depth = 1});
        (void)integrator.render_batch(spp);
        check(integrator.numerical_failure_pixels() == 0u, "layered path arithmetic");
        return average(integrator.film());
    };
    near(render(711, 2048), {.7f, .7f, .7f}, .008f, "layered R/T environment MIS");
    host.environment.reset();
    host.instances[0].material_index = 2;
    host.lights.push_back({.kind = AnalyticLightKind::Point, .position = {0, 0, -2}, .intensity = {4, 4, 4}});
    near(render(891, 16), Vec3{.5f, .3f, .1f} / std::numbers::pi_v<float>, 2e-5f,
         "layered point-light transmission has no continuous MIS competitor");
    host.lights.clear();
    host.meshes.push_back(make_quad_mesh({-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}));
    host.emitters.push_back({.radiance = {1, 1, 1}, .double_sided = true});
    host.instances.push_back({.mesh_index = 1, .material_index = 0, .emitter_index = 0u});
    const auto through_stack = render(3791, 4096);
    host.instances[0].material_index = 0;
    near(through_stack, render(19133, 4096), .008f, "layered area-light NEE and hit MIS match the equivalent leaf");
}
void batch_and_group(runes::Device &device) {
    const auto host = load_scene(std::filesystem::path{SOWILO_SOURCE_DIR} / "scenes/cornell_box/scene.json");
    const auto geometry = upload_scene(device, host);
    auto whole = make_integrator(device, host, geometry, 24, 24, 541, 6);
    check(whole.completed_spp() == 0, "new integrator has completed samples");
    rejects([&] { (void)whole.film(); }, "zero-spp film accepted");
    rejects([&] { (void)whole.film_view(); }, "zero-spp device film accepted");
    rejects([&] { (void)whole.render_batch(0); }, "zero-sized sample batch accepted");
    const auto stats = whole.render_batch(7);
    check(stats.first_sample == 0 && stats.sample_count == 7 && stats.completed_spp == 7,
          "batch statistics sample interval");
    check(std::isfinite(stats.cpu_ms) && stats.cpu_ms >= 0 && std::isfinite(whole.compile_ms()) &&
              whole.compile_ms() >= 0,
          "invalid host/compile timings");
    check(!stats.gpu_ms || (std::isfinite(*stats.gpu_ms) && *stats.gpu_ms >= 0), "invalid GPU timing");
    const auto complete = whole.film();
    sowilo::test::snapshot_film("surface-batch", complete);
    same(complete, whole.film_view().download());
    auto checked = make_integrator(device, host, geometry, 24, 24, RenderSettings{.seed = 541, .depth = 6});
    (void)checked.render_batch(7);
    same(complete, checked.film());
    const auto mean = average(complete);
    check(finite(mean) && mean[0] > 0 && mean[1] > 0 && mean[2] > 0, "Cornell area-light image is black or invalid");
    auto split = make_integrator(device, host, geometry, 24, 24, RenderSettings{541, 6}, {4, 16, 1});
    (void)split.render_batch(3);
    const auto old_view = split.film_view();
    split.submit_batch(4);
    check(!old_view.valid(), "pending write left an old Film view valid");
    rejects([&] { (void)old_view.download(); }, "old view read pending sums");
    check(split.completed_spp() == 3, "submitted samples were reported completed");
    rejects([&] { split.submit_batch(1); }, "overlapping batch accepted");
    rejects([&] { (void)split.render_batch(1); }, "synchronous batch overlapped pending work");
    rejects([&] { (void)split.film(); }, "pending sums were downloaded");
    rejects([&] { (void)split.film_view(); }, "pending device sums were published");
    rejects([&] { (void)split.aov(Aov::Ng); }, "pending AOV was downloaded");
    rejects([&] { (void)split.volume_statistics(); }, "pending volume statistics were downloaded");
    std::optional<BatchStatistics> ready;
    while (!(ready = split.wait_batch_for(std::chrono::milliseconds{5}))) {
    }
    const auto second = *ready;
    check(second.elapsed_ms >= 0 && std::isfinite(second.elapsed_ms), "invalid completion timing");
    rejects([&] { (void)split.poll_batch(); }, "completion was published twice");
    rejects([&] { (void)split.wait_batch_for(std::chrono::milliseconds{5}); }, "wait published completion twice");
    check(!old_view.valid(), "later batch left a stale device view valid");
    rejects([&] { (void)old_view.download(); }, "stale device view downloaded newer sums");
    check(second.first_sample == 3 && second.completed_spp == 7, "global sample index reset in second batch");
    same(complete, split.film());
    auto individual = make_integrator(device, host, geometry, 24, 24, 541, 6);
    for (unsigned i = 1; i <= 7; ++i) {
        const auto sample = individual.render_batch(1);
        check(sample.first_sample == i - 1 && sample.completed_spp == i, "single-sample interval");
    }
    same(complete, individual.film());
    const auto retained = [&] {
        auto owner = std::move(split);
        return owner.film_view();
    }();
    same(complete, retained.download());
    rejects([&] { (void)split.volume_statistics(); }, "moved-from renderer returned volume statistics");
    rejects([&] { (void)whole.render_batch(std::numeric_limits<std::uint32_t>::max()); },
            "sample interval overflow accepted");
    same(complete, whole.film());
    {
        auto pending_owner = std::move(whole);
        pending_owner.submit_batch(1);
    }
    std::cout << "Cornell finite area lighting and 7 vs 3+4 samples across threadgroup shapes passed\n";
}
void thin_lens_paths(runes::Device &device) {
    auto host = environment_plane();
    host.environment.reset();
    host.camera = {{-.05f, 0, 2}, {-.05f, 0, 0}, {0, 1, 0}, 1.f};
    host.camera.lens_radius = .5f;
    host.meshes[0] = make_quad_mesh({-10, -10, 0}, {0, -10, 0}, {0, 10, 0}, {-10, 10, 0});
    host.emitters.push_back({"half-plane", {1, 1, 1}, true});
    host.instances[0].emitter_index = 0u;
    const auto scene = upload_scene(device, host);
    for (auto sampler : {SamplerKind::Independent, SamplerKind::Sobol}) {
        for (float focus : {1.f, 2.f}) {
            host.camera.focal_distance = focus;
            const RenderSettings settings{.seed = 439, .depth = 0, .sampler = sampler};
            auto full = make_integrator(device, host, scene, 8, 8, settings);
            (void)full.render_batch(256);
            const auto film = full.film();
            const auto mean = average(film);
            if (focus == 2.f)
                near(mean, {1, 1, 1}, 0.f, "focal-plane edge stays sharp across lens samples");
            else {
                check(mean[0] > .45f && mean[0] < .7f, "defocused edge must blur across lens samples");
                auto split = make_integrator(device, host, scene, 8, 8, settings);
                (void)split.render_batch(93);
                (void)split.render_batch(163);
                same(film, split.film());
            }
        }
    }
}

void film_response_paths(runes::Device &device) {
    auto host = environment_plane();
    host.environment.reset();
    host.camera.fov_degrees = 1.f;
    host.meshes[0] = make_quad_mesh({-10, -10, 0}, {0, -10, 0}, {0, 10, 0}, {-10, 10, 0});
    host.emitters.push_back({"half-plane", {0, 0, 20}, true});
    host.instances[0].emitter_index = 0u;
    const auto scene = upload_scene(device, host);
    auto raw = make_integrator(device, host, scene, 1, 1, 571, 0);
    (void)raw.render_batch(4096);
    const auto raw_mean = average(raw.film());
    check(raw_mean[2] > 9.f && raw_mean[2] < 11.f, "half-plane fixture sees both bright and black paths");
    host.film.iso = 200.f;
    host.film.max_component = 2.f;
    auto processed = make_integrator(device, host, scene, 1, 1, 571, 0);
    (void)processed.render_batch(197);
    (void)processed.render_batch(3899);
    const auto result = average(processed.film());
    near(result, {0, 0, raw_mean[2] * (2.f / (20.f * .95053215f))}, .0001f,
         "sensor clamp applies to individual paths before averaging, including split batches");
}

void depth_one_reference(runes::Device &device) {
    auto host = environment_plane();
    const auto geometry = upload_scene(device, host);
    const Vec3 expected{.4f, 1.2f, .4f};
    auto zero = make_integrator(device, host, geometry, 4, 4, 23, 0);
    (void)zero.render_batch(1);
    near(average(zero.film()), {}, 0.f, "depth zero must not scatter off matte");
    std::optional<Film> first_depth;
    for (const unsigned depth : {1u, 2u}) {
        auto integrator = make_integrator(device, host, geometry, 16, 16, 23, depth);
        (void)integrator.render_batch(256);
        const auto film = integrator.film();
        const auto result = average(film);
        // Independent analytic integral of constant environment radiance against
        // a Lambert BSDF: integral_hemisphere (albedo/pi)*L*cos dOmega = albedo*L.
        // A depth of one allows one BSDF scatter plus its terminal emission ray.
        // Both NEE and BSDF-hit MIS competitors must contribute at that depth.
        near(result, expected, .02f, "constant-environment Lambert integral at depth " + std::to_string(depth));
        if (first_depth)
            same(*first_depth, film);
        else
            first_depth = film;
        std::cout << "Lambert environment depth " << depth << ": " << result[0] << ',' << result[1] << ',' << result[2]
                  << '\n';
    }
    host.environment->projection = EnvironmentProjection::EqualArea;
    auto equal_area = make_integrator(device, host, geometry, 16, 16, 23, 1);
    (void)equal_area.render_batch(256);
    near(average(equal_area.film()), expected, .02f, "equal-area Lambert integral with both MIS strategies");
}

void specular_path_regression(runes::Device &device) {
    auto render_mean = [&](const HostScene &host, unsigned depth, unsigned spp) {
        const auto scene = upload_scene(device, host);
        auto integrator = make_integrator(device, host, scene, 8, 8, 813, depth);
        (void)integrator.render_batch(spp);
        return average(integrator.film());
    };
    auto host = environment_plane();
    host.camera.fov_degrees = 1.f;
    host.materials[0] =
        Material{.name = "mirror", .kind = MaterialKind::Conductor, .eta = {1, 1, 1}, .k = {2, 2, 2}, .roughness = 0.f};
    near(render_mean(host, 1, 32), {.5f, 1.f, .25f}, .002f,
         "delta mirror sees environment with Fresnel and unit MIS weight");
    host.environment.reset();
    host.emitters.push_back({"overhead", {2, 4, 1}, true});
    host.meshes.push_back(make_quad_mesh({-100, -100, 3}, {100, -100, 3}, {100, 100, 3}, {-100, 100, 3}));
    host.instances.push_back(Instance{.name = "light", .mesh_index = 1, .material_index = 0, .emitter_index = 0u});
    near(render_mean(host, 1, 32), {1, 2, .5f}, .002f, "delta mirror sees area emitter with unit MIS weight");

    // Two interfaces of the same slab have reciprocal radiance eta factors.
    // With a constant environment on both sides, every complete path is white.
    host = environment_plane();
    host.environment->image.pixels[0] = {1, 1, 1};
    host.camera.fov_degrees = 1.f;
    host.materials[0] = Material{.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f};
    host.meshes.push_back(make_quad_mesh({-100, -100, -1}, {-100, 100, -1}, {100, 100, -1}, {100, -100, -1}));
    host.instances.push_back(Instance{.name = "slab back", .mesh_index = 1, .material_index = 0});
    near(render_mean(host, 12, 1024), {1, 1, 1}, .012f,
         "glass entry/exit eta and roulette preserve constant environment");

    host = environment_plane();
    host.materials[0] = Material{.name = "leaf", .kind = MaterialKind::DiffuseTransmission, .color = {.1f, .2f, .3f}};
    host.environment->image.pixels[0] = {1, 1, 1};
    host.materials[0].transmittance = {.6f, .4f, .2f};
    near(render_mean(host, 2, 1024), {.7f, .6f, .5f}, .02f,
         "diffuse reflection and transmission share the environment MIS estimator");
    host.camera.position[2] = -host.camera.position[2];
    near(render_mean(host, 2, 1024), {.7f, .6f, .5f}, .02f,
         "diffuse transmission remains two-sided with the source geometric normal");

    host = environment_plane();
    host.environment->image.pixels[0] = {1, 1, 1};
    host.camera.fov_degrees = 1.f;
    host.materials[0] = Material{.name = "buried metal",
                                 .kind = MaterialKind::CoatedConductor,
                                 .eta = {.3f, .6f, .9f},
                                 .k = {3, 4, 5},
                                 .thickness = 100,
                                 .roughness = 0,
                                 .ior = 1.5f};
    near(render_mean(host, 2, 1024), {.04f, .04f, .04f}, .004f,
         "smooth coat over an absorbed metal substrate uses delta MIS and independent walk samples");

    host = environment_plane();
    host.camera = {{-.75f, -.75f, 2}, {-.75f, -.75f, 0}, {0, 1, 0}, 1.f};
    host.environment->image.pixels[0] = {1, 1, 1};
    host.meshes[0] = make_quad_mesh({-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0});
    const std::array<Vec2, 4> uv{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
    for (unsigned i = 0; i < 4; ++i) {
        host.meshes[0].vertices[i].uv = uv[i];
        host.meshes[0].vertices[i].has_uv = true;
    }
    host.checkers.push_back(Checker{.name = "cells", .even = {.8f, .8f, .8f}, .odd = {}, .uv_scale = {4, 4}});
    host.textures.push_back({.name = "cells", .operation = TextureOperation::Checker});
    host.materials[0].color_texture = ColorTextureRef{static_cast<unsigned>(host.textures.size() - 1)};
    near(render_mean(host, 4, 1024), {.8f, .8f, .8f}, .02f, "direct resolved checker");
    host.materials.push_back(
        Material{.name = "matched", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.f});
    host.meshes.push_back(make_quad_mesh({-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}));
    host.instances.push_back(Instance{.name = "matched pane", .mesh_index = 1, .material_index = 1});
    near(render_mean(host, 4, 1024), {.8f, .8f, .8f}, .02f,
         "index-matched transmission preserves the resolved checker footprint");
}
void self_intersection_regression(runes::Device &device) {
    using namespace runes;
    using namespace sowilo::dsl;
    const auto host = environment_plane();
    const auto scene = upload_scene(device, host);
    const auto env = upload_environment(device, make_environment_distribution(*host.environment));
    const auto camera_data = perspective_data(host.camera);
    const auto camera = check_runes(device.create_buffer<float4>(std::span{camera_data}));
    constexpr unsigned count = 256u * 256u;
    auto output = device.create_buffer<float4>(count);
    const auto prepared = prepare_sampler(device, SamplerKind::Independent, 23);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        const auto i = dispatch_id().x, pixel = i / 256u, sample = i % 256u;
        auto sampler = prepared.create(pixel, sample);
        const auto jx = sampler.next_1d(), jy = sampler.next_1d();
        const auto ray = perspective_ray(camera, pixel % 16u, pixel / 16u, 16u, 16u, jx, jy).ray;
        const auto random = path_sampling::sample_bounce(sampler);
        const auto light = sowilo::dsl::environment_sample(env, random[1], random[2], random[3]);
        const auto hit = scene.accel->trace_closest(ray);
        Var<runes::float4> ledger = float4{};
        if_(hit.hit, [&] {
            const auto surface = surface_interaction(scene, hit, ray, 0.f);
            const auto cosine = dot(surface.ng, light.wi);
            if_(cosine > 0.f, [&] {
                const auto magnitude = max(absolute_max(surface.position), 1.f);
                const auto distance = magnitude * (32.f * 0x1p-23f);
                const auto legacy_error = make_float3(distance, distance, distance);
                const auto old_origin = offset_ray_origin(surface.position, surface.ng, light.wi, legacy_error);
                const auto new_origin =
                    offset_ray_origin(surface.position, surface.ng, light.wi, surface.position_error);
                const auto old_hit =
                    scene.accel->trace_closest(Ray{old_origin, light.wi, 0.f, 0x1.fffffep127f});
                const auto new_hit =
                    scene.accel->trace_closest(Ray{new_origin, light.wi, 0.f, 0x1.fffffep127f});
                Var<float> old_t = 0.f;
                if_(old_hit.hit, [&] { old_t.store(old_hit.t); });
                ledger.store(
                    make_float4(4.f * cosine, cast<float>(old_hit.hit), old_t.load(), cast<float>(new_hit.hit)));
            });
        });
        out.write(i, ledger.load());
    };
    const auto pipeline = check_runes(device.compile(kernel));
    CommandEncoder commands;
    check_runes(commands.dispatch(pipeline(output), count));
    check_runes(check_runes(device.submit(std::move(commands))).wait());
    const auto values = check_runes(output.download());
    double before = 0., after_legacy = 0.;
    unsigned old_hits = 0, new_hits = 0;
    float min_t = std::numeric_limits<float>::max(), max_t = 0.f;
    for (const auto &value : values) {
        before += value[0];
        after_legacy += value[1] ? 0. : value[0];
        old_hits += value[1] != 0.f;
        new_hits += value[3] != 0.f;
        if (value[1]) {
            min_t = std::min(min_t, value[2]);
            max_t = std::max(max_t, value[2]);
        }
    }
    check(new_hits == 0u, "scale-aware ray offset self-intersects the large plane");
    check(std::abs(before / count - 1.00420346097) < 1e-5,
          "diagnostic samples differ from independent PCG Lambert estimate");
    // The old method need not fail on another device; only the new visibility is a contract.
    std::cout << "large-plane visibility: legacy false hits=" << old_hits << ", t=[" << (old_hits ? min_t : 0.f) << ','
              << max_t << "], new false hits=" << new_hits << ", unoccluded estimator=" << before / count
              << ", legacy=" << after_legacy / count << '\n';
}
void geometric_scale_regression(runes::Device &device) {
    using namespace runes;
    using namespace sowilo::dsl;
    for (unsigned scenario = 0; scenario != 3; ++scenario) {
        auto host = environment_plane();
        if (scenario == 0)
            for (auto &vertex : host.meshes[0].vertices) vertex.position = vertex.position * 1e-7f;
        if (scenario == 2)
            host.instances[0].object_to_world = runes::matrix_from_rows<4>(
                {-1.25f, .35f, .15f, 1200.f, .25f, .7f, 0.f, -300.f, .2f, -.1f, 2.f, 17.f, 0, 0, 0, 1});
        const auto scene = upload_scene(device, host);
        const auto &m = host.instances[0].object_to_world;
        const auto &vertices = host.meshes[0].vertices;
        const auto a = transform_point(m, vertices[0].position), b = transform_point(m, vertices[1].position),
                   c = transform_point(m, vertices[2].position);
        const auto center = a * .3f + b * .3f + c * .4f;
        const auto n = checked_normalize(cross(b - a, c - a));
        const auto tangent = checked_normalize(b - a);
        const float separation = length(b - a) * .01f;
        const auto incoming = (center + n * separation);
        auto output = device.create_buffer<float4>(4);
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            const auto i = dispatch_id().x;
            const Ray ray{Float3{incoming}, Float3{(-n)}, 0.f, 2.f * separation};
            const auto hit = scene.accel->trace_closest(ray);
            Var<runes::float4> result = float4{-2, 0, 0, 0};
            if_(hit.hit, [&] {
                const auto surface = surface_interaction(scene, hit, ray, 0.f);
                Var<float> side = 1.f, grazing = 0.f;
                if_(i >= 2u, [&] { side.store(-1.f); });
                if_(i % 2u != 0u, [&] { grazing.store(1000.f); });
                const auto outgoing =
                    normalize_safe(surface.ng * side + Float3{tangent} * grazing, 1e-30f);
                const auto moved = offset_ray_origin(surface.position, surface.ng, outgoing, surface.position_error);
                const auto blocked = scene.accel->occluded(Ray{moved, outgoing, 0.f, separation});
                const auto distance = dot(moved - surface.position, surface.ng * side);
                result.store(make_float4(cast<float>(blocked), distance,
                                         sqrt(dot(moved - surface.position, moved - surface.position)),
                                         Float{separation}));
            });
            out.write(i, result.load());
        };
        const auto pipeline = check_runes(device.compile(kernel));
        CommandEncoder commands;
        check_runes(commands.dispatch(pipeline(output), 4u));
        check_runes(check_runes(device.submit(std::move(commands))).wait());
        const auto values = check_runes(output.download());
        for (const auto &value : values) {
            check(value[0] == 0.f,
                  "normal/grazing forward/reverse offset self-hit at geometry scale " + std::to_string(scenario));
            check(value[1] > 0.f, "offset did not move outside oriented triangle");
            check(value[2] < separation * .01f,
                  "ray offset could skip nearby geometry at scale " + std::to_string(scenario));
        }
    }
    std::cout << "tiny/large/nonuniform mirrored-shear geometry: forward/reverse and grazing offsets passed\n";
}
void finite_failure(runes::Device &device) {
    if constexpr (!numerical_checks) return;
    auto host = environment_plane();
    host.materials[0].color = {1, 1, 1};
    const float extreme = std::numeric_limits<float>::max();
    host.environment->image.pixels[0] = {extreme, extreme, extreme};
    const auto geometry = upload_scene(device, host);
    rejects([&] { auto bad = make_integrator(device, host, geometry, 8, 8, 11, ~0u); },
            "terminal ray depth overflow accepted");
    auto normal = make_integrator(device, host, geometry, 8, 8, 11, 1);
    (void)normal.render_batch(2);
    (void)normal.render_batch(2);
    check(normal.numerical_failure_pixels() > 0u, "normal rendering lost numerical failures");
    auto normal_split = make_integrator(device, host, geometry, 8, 8, 11, 1);
    for (unsigned i = 0; i < 4; ++i) (void)normal_split.render_batch(1);
    check(normal.numerical_failure_pixels() == normal_split.numerical_failure_pixels(),
          "batch size changed numerical failure reporting");
    auto integrator = make_integrator(device, host, geometry, 8, 8, RenderSettings{.seed = 11, .depth = 1});
    (void)integrator.render_batch(2);
    (void)integrator.render_batch(2);
    const auto preview = integrator.film_view();
    check(preview.valid(), "numerical readback blocked preview completion");
    rejects([&] { (void)preview.download(); }, "device view download bypassed numerical validation");
    rejects([&] { integrator.validate(); }, "checkpoint missed accumulated numerical failure");
    check(!preview.valid(), "failed checkpoint left a usable preview view");
    rejects([&] { (void)integrator.film(); }, "failed batch produced a usable film");
    rejects([&] { (void)integrator.film_view(); }, "failed batch produced a device film");
    rejects([&] { integrator.submit_batch(1); }, "failed integrator accepted a submission");
    rejects([&] { (void)integrator.poll_batch(); }, "failed integrator published completion");
    rejects([&] { (void)integrator.wait_batch_for(std::chrono::milliseconds{5}); },
            "failed integrator accepted a wait");
    rejects([&] { (void)integrator.render_batch(1); }, "failed integrator resumed a partial sum");
}
void area_pdf_overflow_failure(runes::Device &device) {
    if constexpr (!numerical_checks) return;
    auto host = environment_plane();
    host.environment.reset();
    constexpr float radius = 1e-7f, distance = 1e14f;
    host.meshes.push_back(make_quad_mesh({-radius, -radius, distance}, {radius, -radius, distance},
                                         {radius, radius, distance}, {-radius, radius, distance}));
    host.emitters.push_back({.name = "tiny distant emitter", .radiance = {1, 1, 1}, .double_sided = true});
    host.instances.push_back({.name = "tiny distant emitter", .mesh_index = 1u, .emitter_index = 0u});
    const auto &vertices = host.meshes.back().vertices;
    const float inverse_area =
        2.f / length(cross(vertices[1].position - vertices[0].position, vertices[2].position - vertices[0].position));
    const float distance_squared = distance * distance;
    check(std::isfinite(inverse_area) && std::isfinite(distance_squared) &&
              double(inverse_area) * distance_squared > std::numeric_limits<float>::max(),
          "overflow fixture requires finite area/distance but an unrepresentable directional density");
    const auto scene = upload_scene(device, host);
    auto integrator = make_integrator(device, host, scene, 8, 8, RenderSettings{.seed = 11, .depth = 1});
    bool rejected = false;
    (void)integrator.render_batch(1);
    try {
        (void)integrator.film();
    } catch (const std::runtime_error &error) {
        check(std::string{error.what()}.find("non-finite path arithmetic at pixel") != std::string::npos,
              "area PDF overflow failed for an unrelated reason: " + std::string{error.what()});
        rejected = true;
    }
    check(rejected, "overflowing area-to-solid-angle density was silently discarded as a null light event");
    check(integrator.completed_spp() == 1u, "completion must track device work independently of numerical validation");
    rejects([&] { (void)integrator.film(); }, "area PDF overflow produced a usable film");
    rejects([&] { (void)integrator.render_batch(1); }, "area PDF overflow resumed a partial sum");
    host.emitters.push_back({.name = "receiver emission", .radiance = {2, 3, 4}, .double_sided = true});
    host.instances[0].emitter_index = 1u;
    const auto emitting_scene = upload_scene(device, host);
    auto terminal = make_integrator(device, host, emitting_scene, 8, 8,
                                    RenderSettings{.seed = 11, .depth = 0, .light_sampler = LightSamplerKind::Uniform});
    (void)terminal.render_batch(4);
    for (const auto value : terminal.film().sums()) near(value, {8, 12, 16}, 0, "terminal emission changed");
    // A later light-sampling failure must preserve the receiver's emission.
    auto normal = make_integrator(device, host, emitting_scene, 8, 8,
                                  RenderSettings{.seed = 11, .depth = 1, .light_sampler = LightSamplerKind::Uniform});
    (void)normal.render_batch(4);
    rejects([&] { (void)normal.film_view().download(); }, "failed light PDF was exported");
    check(terminal.numerical_failure_pixels() == 0u, "finite terminal emission reported a failure");
    check(normal.numerical_failure_pixels() > 0u, "light PDF failure was not recorded");
    auto split = make_integrator(device, host, emitting_scene, 8, 8,
                                 RenderSettings{.seed = 11, .depth = 1, .light_sampler = LightSamplerKind::Uniform});
    for (unsigned i = 0; i < 4; ++i) (void)split.render_batch(1);
    check(normal.numerical_failure_pixels() == split.numerical_failure_pixels(), "batch size changed failure status");

    // Inject the same PDF overflow into a large, reachable emitter so BSDF
    // hits exercise the MIS failure without relying on hitting a tiny light.
    host.meshes[1] = make_quad_mesh({-100, -100, 10}, {100, -100, 10}, {100, 100, 10}, {-100, 100, 10});
    const auto reachable_scene = upload_scene(device, host);
    const RenderSettings settings{.seed = 11, .depth = 1, .light_sampler = LightSamplerKind::Uniform};
    auto reference = make_integrator(device, host, reachable_scene, 8, 8, settings);
    (void)reference.render_batch(4);
    check(average(reference.film())[0] > 2.f, "MIS fixture did not receive the second emitter");
    auto resources = prepare_render_resources(device, host, settings);
    auto densities = check_runes(resources.lights.area.inverse_area.download());
    const auto triangles = check_runes(resources.lights.area.triangles.download());
    for (std::size_t i = 0; i < densities.size(); ++i)
        if (triangles[i][0] == 1u) densities[i] = std::numeric_limits<float>::max();
    resources.lights.area.inverse_area = check_runes(device.create_immutable_buffer<float>(densities));
    PathRenderer failed_pdf{device, reachable_scene, resources, 8, 8, settings};
    (void)failed_pdf.render_batch(4);
    rejects([&] { (void)failed_pdf.film(); }, "failed MIS light PDF was exported");
    std::cout << "finite tiny-light area and distance with overflowing directional PDF fail the render\n";
}
void light_strategy_means(runes::Device &device) {
    for (bool sky : {false, true}) {
        auto host = load_scene(std::filesystem::path{SOWILO_SOURCE_DIR} / "scenes/cornell_box/scene.json");
        if (sky) host.environment = environment_plane().environment;
        const auto scene = upload_scene(device, host);
        std::optional<Vec3> reference;
        for (auto strategy : {LightSamplerKind::Uniform, LightSamplerKind::Power, LightSamplerKind::Bvh}) {
            auto render =
                make_integrator(device, host, scene, 24, 24, RenderSettings{51, 4, SamplerKind::Independent, strategy});
            (void)render.render_batch(256);
            const auto mean = average(render.film());
            if (reference)
                near(mean, *reference, .04f, "light strategies agree within sampling error");
            else
                reference = mean;
        }
    }
    auto host = environment_plane();
    host.environment.reset();
    host.emitters.push_back({"visible", {.2f, .5f, 4.f}, true});
    host.instances[0].emitter_index = 0;
    auto scene = upload_scene(device, host);
    auto emission = make_integrator(device, host, scene, 2, 2, 19, 0);
    (void)emission.render_batch(1);
    near(average(emission.film()), {.2f, .5f, 4.f}, 0, "depth zero visible emission");
    host = environment_plane();
    host.camera.target = {0, 0, 3};
    scene = upload_scene(device, host);
    auto sky = make_integrator(device, host, scene, 2, 2, 19, 0);
    (void)sky.render_batch(1);
    near(average(sky.film()), {1, 2, .5f}, 0, "depth zero visible environment");
}
void mapped_normal_aov(runes::Device &device) {
    auto host = environment_plane();
    host.textures.push_back({.name = "tangent-normal", .value = {.8f, .5f, .9f}});
    host.materials[0].normal_texture = ColorTextureRef{0};
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{
        .seed = 37, .depth = 0, .aovs = aov_bit(Aov::Ng) | aov_bit(Aov::Ns) | aov_bit(Aov::NsRaw)};
    auto integrator = make_integrator(device, host, scene, 4, 4, settings);
    (void)integrator.render_batch(1);
    near(average(integrator.aov(Aov::Ns)), {.8f, .5f, .9f}, 2e-6f, "path shader applies tangent-space normal map");
    near(average(integrator.aov(Aov::Ng)), {.5f, .5f, 1.f}, 2e-6f, "mapped material retains geometric normal");
    near(average(integrator.aov(Aov::NsRaw)), {.5f, .5f, 1.f}, 2e-6f, "mapped material retains source normal");
}
void film_precision_paths(runes::Device &device) {
    auto host = environment_plane();
    host.environment.reset();
    const Vec3 emission{.1f, .001f, 3.25f};
    host.emitters.push_back({"precision", emission, true});
    host.instances[0].emitter_index = 0;
    host.textures.push_back({.name = "constant-normal", .value = {.8f, .5f, .9f}});
    host.materials[0].normal_texture = ColorTextureRef{0};
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{
        .seed = 37, .depth = 0, .aovs = aov_bit(Aov::Ng) | aov_bit(Aov::Ns) | aov_bit(Aov::NsRaw)};
    auto whole = make_integrator(device, host, scene, 1, 1, settings);
    auto split = make_integrator(device, host, scene, 1, 1, settings);
    constexpr unsigned count = 8191;
    (void)whole.render_batch(count);
    (void)split.render_batch(1);
    const auto normal_reference = split.aov(Aov::Ns).average(0);
    (void)split.render_batch(4093);
    (void)split.render_batch(count - 4094);
    whole.validate();
    split.validate();
    const auto film = whole.film();
    near(film.average(0), emission, 0, "8191 constant HDR paths resolve to their independent analytic average");
    check(!is_zero(film.residual(0)), "high-sample Film fixture did not retain any compensation");
    same(film, split.film());
    same(film, whole.film_view().download());
    same(film, DeviceFilmView::upload(device, film).download());
    for (auto aov : {Aov::Ng, Aov::Ns, Aov::NsRaw}) same(whole.aov(aov), split.aov(aov));
    near(whole.aov(Aov::Ns).average(0), normal_reference, 2e-6f,
         "normal AOV high-sample accumulation preserves its one-sample reference");
}
void sampled_aovs(runes::Device &device) {
    auto host = environment_plane();
    host.meshes[0] = make_quad_mesh({-.3f, -.3f, 0}, {.3f, -.3f, 0}, {.3f, .3f, 0}, {-.3f, .3f, 0});
    for (auto &vertex : host.meshes[0].vertices) {
        vertex.normal = {0, 0, -1};
        vertex.has_normal = true;
    }
    const auto scene = upload_scene(device, host);
    const auto masks = boundary_masks(host.meshes);
    check(masks.size() == 2 && masks[0] != 7 && masks[1] != 7, "quad diagonal is not a boundary");
    for (auto sampler : {SamplerKind::Independent, SamplerKind::Sobol}) {
        RenderSettings settings{19, 2, sampler, LightSamplerKind::Bvh, 15};
        auto whole = make_integrator(device, host, scene, 16, 16, settings);
        auto split = make_integrator(device, host, scene, 16, 16, settings);
        (void)whole.render_batch(11);
        (void)split.render_batch(3);
        check(split.aov(Aov::Ng).samples_per_pixel() == 3, "partial AOV sample count");
        (void)split.render_batch(8);
        settings.aovs = 0;
        auto beauty = make_integrator(device, host, scene, 16, 16, settings);
        (void)beauty.render_batch(11);
        same(beauty.film(), whole.film());
        same(whole.film(), split.film());
        for (unsigned i = 0; i < 4; ++i) same(whole.aov(static_cast<Aov>(i)), split.aov(static_cast<Aov>(i)));
        const auto ng = whole.aov(Aov::Ng), ns = whole.aov(Aov::Ns), raw = whole.aov(Aov::NsRaw);
        bool edge = false, background = false;
        for (unsigned p = 0; p < 256; ++p) {
            const auto n = ng.average(p);
            near(ns.average(p), n, 0.f, "corrected normal");
            near(raw.average(p), {n[0], n[1], 0}, 1e-6f, "raw normal retains authored orientation");
            near(n, {n[2] * .5f, n[2] * .5f, n[2]}, 1e-6f, "normal diagnostic encoding");
            edge |= n[2] > 0 && n[2] < 1;
            background |= n[2] == 0;
            if (sampler == SamplerKind::Independent) {
                unsigned hits = 0;
                for (unsigned s = 0; s < 11; ++s) {
                    sampling::Pcg32 rng{19, p, s};
                    const double x = (2. * ((p % 16) + rng.next()) / 16. - 1.) * std::tan(std::numbers::pi / 12.) * 2.;
                    const double y = (1. - 2. * ((p / 16) + rng.next()) / 16.) * std::tan(std::numbers::pi / 12.) * 2.;
                    hits += std::abs(x) < .3 && std::abs(y) < .3;
                }
                near(n, {hits / 22.f, hits / 22.f, hits / 11.f}, 1e-6f, "AOV actual camera sample coverage");
            }
        }
        check(edge && background, "AOV edge coverage and black background");
    }
}
void roulette_policy(runes::Device &device) {
    using namespace runes;
    const std::array inputs{float4{.8f, .4f, .1f, 1.f},   float4{.01f, .02f, .03f, 1.f},
                            float4{.1f, .2f, .4f, 1.f},   float4{.125f, .125f, .125f, 4.f},
                            float4{-.3f, .1f, -.4f, 1.f}, float4{.2f, .1f, .15f, .25f},
                            float4{.25f, .5f, .75f, 2.f}, float4{0, 0, 0, 1.f}};
    const std::array expected{1.f, .05f, .4f, 1.f, .4f, .05f, 1.f, .05f};
    const auto input = check_runes(device.create_buffer<float4>(std::span{inputs}));
    auto output = device.create_buffer<float>(inputs.size());
    Kernel1D kernel = [](BufferRead<float4> input, BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        const auto v = input.read(i);
        output.write(i, path_tracing::roulette_survival(make_float3(extract<0>(v), extract<1>(v), extract<2>(v)),
                                                        extract<3>(v)));
    };
    const auto pipeline = check_runes(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    check_runes(commands.dispatch(pipeline(input, output), static_cast<unsigned>(inputs.size())));
    check_runes(check_runes(device.submit(std::move(commands))).wait());
    const auto actual = check_runes(output.download());
    for (unsigned i = 0; i < expected.size(); ++i)
        check(actual[i] == expected[i], "roulette changed high-throughput survival, signed RGB or eta compensation");
}

void shadow_palette(runes::Device &device) {
    using namespace runes;
    auto out = device.create_buffer<float3>(7);
    Kernel1D kernel = [](BufferWrite<float3> out) {
        const auto i = dispatch_id().x;
        out.write(i, sowilo::dsl::shadow_diagnostic_color(i == 0u, i != 1u, i >= 3u, i == 3u, (i >= 4u) & (i <= 5u),
                                                          i == 5u));
    };
    const auto pipeline = check_runes(device.compile(kernel));
    CommandEncoder commands;
    check_runes(commands.dispatch(pipeline(out), 7u));
    check_runes(check_runes(device.submit(std::move(commands))).wait());
    const auto colors = check_runes(out.download());
    const std::array<Vec3, 7> expected{
        {{1, 0, 0}, {.03f, .03f, .03f}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}}};
    for (unsigned i = 0; i < 7; ++i) near((colors[i]), expected[i], 0, "shadow diagnostic palette");
    auto host = environment_plane();
    host.meshes[0] = make_quad_mesh({-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0});
    const auto scene = upload_scene(device, host);
    const auto boundaries = check_runes(device.create_buffer<std::uint32_t>(boundary_masks(host.meshes)));
    Kernel1D trace = [=](BufferWrite<float3> out) {
        const auto i = dispatch_id().x;
        Var<sowilo::Surface> surface;
        surface.position.store(float3{0, 0, 0});
        surface.ng.store(float3{0, 0, 1});
        surface.ns.store(float3{0, 0, 1});
        Var<runes::float3> origin = float3{0, 0, 1}, direction = float3{0, 0, -1};
        if_(i == 0u, [&] { surface.ns.store(float3{0, 0, -1}); });
        if_(i == 1u, [&] { direction.store(float3{0, 0, 1}); });
        if_(i == 3u, [&] { origin.store(float3{0, 0, 1e-5f}); });
        if_((i == 4u) | (i == 5u), [&] {
            origin.store(float3{0, 0, -1});
            direction.store(float3{0, 0, 1});
        });
        if_(i == 5u, [&] { origin.store(float3{-.99f, 0, -1}); });
        // Non-near probes originate a tiny offset from their source surface.
        if_(i != 3u, [&] { surface.position.store(origin.load() + Float3{float3{0, 0, 1e-6f}}); });
        sowilo::dsl::ShadowDiagnostic debug;
        debug.enabled = true;
        debug.boundaries = boundaries;
        if_(i == 2u, [&] { debug.instance.store(1u); });
        sowilo::dsl::record_shadow(scene, surface.load(),
                                   Ray{origin.load(), direction.load(), 0.f, 100.f}, debug);
        out.write(i, debug.color.load());
    };
    const auto trace_pipeline = check_runes(device.compile(trace));
    CommandEncoder traced;
    check_runes(traced.dispatch(trace_pipeline(out), 7u));
    check_runes(check_runes(device.submit(std::move(traced))).wait());
    const auto actual = check_runes(out.download());
    for (unsigned i = 0; i < 7; ++i) near((actual[i]), expected[i], 0, "actual shadow ray classification");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        check(device.capabilities().ray_tracing, "mega path tests require hardware ray queries");
        if (argc > 2 && std::string{argv[2]} == "links") {
            linked_light_paths(device);
            std::cout << "linked light path tests passed\n";
            return 0;
        }
        if (argc > 2 && std::string{argv[2]} == "reuse") {
            scene_program_reuse(device);
            std::cout << "scene program reuse passed\n";
            return 0;
        }
        const std::pair<const char *, void (*)(runes::Device &)> tests[]{
            {"scene program reuse", scene_program_reuse},
            {"batch/group", batch_and_group},
            {"self-intersection", self_intersection_regression},
            {"geometric scales", geometric_scale_regression},
            {"depth one", depth_one_reference},
            {"thin lens", thin_lens_paths},
            {"analytic lights", analytic_paths},
            {"linked lights", linked_light_paths},
            {"motion blur", motion_paths},
            {"mixed materials", mixed_paths},
            {"layered paths", layered_paths},
            {"film response", film_response_paths},
            {"film precision", film_precision_paths},
            {"specular paths", specular_path_regression},
            {"roulette policy", roulette_policy},
            {"finite failure", finite_failure},
            {"area PDF overflow", area_pdf_overflow_failure},
            {"sampled AOVs", sampled_aovs},
            {"mapped normal AOV", mapped_normal_aov},
            {"shadow palette", shadow_palette},
            {"light strategies", light_strategy_means}};
        for (const auto &[name, test] : tests) {
            const auto start = std::chrono::steady_clock::now();
            std::cout << name << " started" << std::endl;
            test(device);
            std::cout << name << " passed in "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s"
                      << std::endl;
        }
        std::cout << "mega path renderer tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
