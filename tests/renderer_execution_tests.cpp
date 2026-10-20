#include "geometry/mesh.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "renderer/path_renderer.hpp"
#include "renderer/resources.hpp"
#include "renderer/aov.hpp"
#include "test_device.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <class F> void rejects(F &&operation) {
    try { operation(); } catch (const std::exception &) { return; }
    throw std::runtime_error("invalid renderer operation succeeded");
}
}
int main() {
    try {
        using namespace sowilo;
        auto device = test::device("interpreter");
        HostScene host;
        host.camera = {{0, 0, 2}, {0, 0, 0}, {0, 1, 0}, 30.f};
        host.meshes.push_back(make_quad_mesh({-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}));
        host.materials.push_back(Material{.kind = MaterialKind::Matte, .color = {.5f, .5f, .5f}});
        host.instances.push_back(Instance{.mesh_index = 0, .material_index = 0});
        Environment environment;
        environment.image = {1, 1, {{1.f, 2.f, .5f}}};
        host.environment = environment;
        // Shading buffers without a native acceleration structure exercise the
        // renderer and the documented miss path on the interpreter.
        const auto geometry = upload_geometry(device, host);
        const auto resources = prepare_render_resources(device, host, {});
        PathRenderer renderer(device, geometry, resources, 2, 2, {});
        rejects([&] { (void)renderer.film(); });
        renderer.submit_batch(2);
        check(renderer.completed_spp() == 0, "submission published uncompleted samples");
        rejects([&] { renderer.submit_batch(1); });
        rejects([&] { (void)renderer.film(); });
        check(!renderer.cancel_pending_batch(), "ordinary submission was cancelled unsafely");
        while (!renderer.wait_batch_for(std::chrono::milliseconds{5})) {}
        check(renderer.completed_spp() == 2, "completed sample count differs");
        const auto first = renderer.film();
        PathRenderer moved(std::move(renderer));
        rejects([&] { (void)renderer.film(); });
        (void)moved.render_batch(1);
        const auto second = moved.film();
        check(first.samples_per_pixel() == 2 && second.samples_per_pixel() == 3,
              "snapshot lifetime or subsequent batch count changed");
        for (unsigned i = 0; i < 4; ++i) {
            const auto p = second.average(i);
            check(finite(p) && p[0] > 0 && p[1] > p[0] && p[2] < p[0],
                  "environment-only rendering lost its radiance");
        }
        const auto aov = render_aovs(device, geometry, host.camera, 2, 2);
        check(aov.pixels.size() == 4, "AOV dimensions changed");
        for (const auto &p : aov.pixels)
            check(!p.hit && p.instance_index == ~0u && p.primitive_index == ~0u &&
                      p.t == std::numeric_limits<float>::max() && p.position[0] == 0.f,
                  "primary AOV miss contract changed");
        rejects([&] { (void)render_aovs(device, geometry, host.camera, 0, 2); });
        std::cout << "renderer batch, cancellation, move, snapshot and primary AOV contracts passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
