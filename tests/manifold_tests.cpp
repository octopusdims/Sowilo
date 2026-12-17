#include "geometry/mesh.hpp"
#include "renderer/path_renderer.hpp"
#include "renderer/resources.hpp"
#include "scene/scene.hpp"
#include "test_device.hpp"
#include <stdexcept>
#include <iostream>

namespace {
using namespace sowilo;

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void exercise(const runes::Device &device) {
    HostScene scene;
    scene.camera = {{0, 0, .3f}, {0, 0, 0}, {0, 1, 0}, 12.f};
    scene.meshes.push_back(make_quad_mesh({-3, -3, 0}, {3, -3, 0}, {3, 3, 0}, {-3, 3, 0}));
    scene.meshes.push_back(make_box_mesh({-2, -2, 1}, {2, 2, 1.25f}));
    scene.materials.push_back(Material{.name = "receiver", .kind = MaterialKind::Matte, .color = {.8f, .8f, .8f}});
    scene.materials.push_back(
        Material{.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    scene.instances.push_back(Instance{.name = "receiver"});
    scene.instances.push_back(Instance{
        .name = "glass", .mesh_index = 1, .material_index = 1, .reverse_orientation = true, .mnee_caster = true});
    scene.lights.push_back(
        AnalyticLight{.name = "sun", .kind = AnalyticLightKind::Directional, .direction = {0, 0, -1}});
    RenderSettings settings{.depth = 3, .mnee = true, .mnee_statistics = true, .mnee_trial_batch = 8};
    const auto geometry = upload_scene(device, scene);
    const auto resources = prepare_render_resources(device, scene, settings);
    PathRenderer renderer{device, geometry, resources, 3, 2, settings};
    renderer.submit_batch(4);
    check(!renderer.completed_spp(), "premature completion");
    bool unreadable = false;
    try {
        (void)renderer.film_view();
    } catch (const std::logic_error &) {
        unreadable = true;
    }
    check(unreadable, "partial film published");
    while (!renderer.wait_batch_for(std::chrono::milliseconds(5))) {
    }
    const auto first = renderer.film();
    const auto counts = renderer.manifold_statistics();
    check(counts.at("inverse_trials") > 0 && counts.at("connections") > 0, "no manifold energy");
    auto prior = renderer.rebind_outputs(renderer.make_outputs(3, 2));
    check(prior && prior->completed_spp() == 4 && !renderer.completed_spp(), "incorrect film retirement");
    check(!renderer.manifold_statistics().at("connections"), "counters leaked into new film");
    (void)renderer.render_batch(1);
    (void)renderer.render_batch(3);
    const auto second = renderer.film();
    for (unsigned i = 0; i < 6; ++i)
        check(first.average(i) == second.average(i) && finite(second.average(i)), "split batch changed sample order");
    check(!renderer.numerical_failure_pixels(), "invalid manifold path");
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected a native backend name");
        exercise(sowilo::test::device(argv[1]));
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
