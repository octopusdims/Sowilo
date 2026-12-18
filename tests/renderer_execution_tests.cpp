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
#include <type_traits>
#include <utility>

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
        check(moved.compilation_diagnostics().program_cache_hit == false, "first path specialization should miss");
        static_assert(!std::is_copy_constructible_v<PathOutputs> && std::is_nothrow_move_constructible_v<PathOutputs>);
        rejects([&] { (void)moved.make_outputs(0, 2); });
        rejects([&] { (void)moved.make_outputs(65536, 65536); });
        auto next = moved.make_outputs(3, 1);
        rejects([&] { (void)next.film_view(); });
        moved.submit_batch(1);
        rejects([&] { (void)moved.rebind_outputs(std::move(next)); });
        while (!moved.wait_batch_for(std::chrono::milliseconds{5})) {}
        const auto last_view = moved.film_view();
        auto retired = moved.rebind_outputs(std::move(next));
        check(retired && retired->completed_spp() == 4 && last_view.valid() && !moved.completed_spp(),
              "rebinding did not preserve the previous completed publication");
        rejects([&] { (void)moved.film_view(); });
        rejects([&] { (void)moved.rebind_outputs(std::move(next)); });
        rejects([&] { (void)moved.rebind_outputs(std::move(*retired)); });
        rejects([&] { (void)retired->aov(Aov::Ng); });
        check(!moved.rebind_outputs(moved.make_outputs(3, 1)), "an untouched output set was published");
        check(moved.compilation_diagnostics().program_cache_hit == true &&
                  !moved.compilation_diagnostics().program_cache_lookup_ms && !moved.compile_ms() &&
                  !moved.recording_diagnostics().recording_ms && !moved.recording_diagnostics().record_validation_ms,
              "direct output rebinding reported a cache lookup or stale preparation");
        (void)moved.render_batch(1);
        check(moved.completed_spp() == 1 && moved.film().width() == 3 && moved.film().height() == 1 &&
                  last_view.valid() && last_view.download().samples_per_pixel() == 4 &&
                  retired->film().samples_per_pixel() == 4 && !retired->numerical_failure_pixels(),
              "previous and current output accumulations interfered");
        const auto current = moved.film_view();
        const auto other = test::device("interpreter");
        PathRenderer foreign(other, upload_geometry(other, host), prepare_render_resources(other, host, {}), 2, 2, {});
        auto foreign_outputs = foreign.make_outputs(2, 2);
        rejects([&] { (void)moved.rebind_outputs(std::move(foreign_outputs)); });
        check(!foreign.rebind_outputs(std::move(foreign_outputs)), "failed rebind consumed the destination");
        RenderSettings requested{.aovs = aov_bit(Aov::Ng)};
        PathRenderer with_aov(device, geometry, resources, 2, 2, requested);
        check(with_aov.compilation_diagnostics().program_cache_hit == false, "changed AOV mask reused a program");
        auto diagnostic = with_aov.make_outputs(2, 2);
        rejects([&] { (void)moved.rebind_outputs(std::move(diagnostic)); });
        requested.volume_statistics = true;
        PathRenderer with_counts(device, geometry, resources, 2, 2, requested);
        check(with_counts.compilation_diagnostics().program_cache_hit == false, "statistics reused the AOV-only program");
        rejects([&] { (void)with_counts.rebind_outputs(std::move(diagnostic)); });
        check(current.valid() && moved.completed_spp() == 1 && current.download().width() == 3,
              "a rejected output set changed the active publication");
        check(!with_aov.rebind_outputs(std::move(diagnostic)), "failed layout check consumed the output set");
        (void)moved.render_batch(1);
        check(!current.valid() && last_view.valid(), "a batch invalidated the wrong publication");
        {
            // Every primary ray crosses the same absorbing slab. The interval
            // count per sample is independent of jitter and image dimensions.
            auto fog = host;
            fog.media.push_back(Medium{.kind = MediumKind::Homogeneous, .sigma_a = {.1f, .1f, .1f}});
            fog.volumes.push_back(Volume{.bounds = {{-4, -4, .5f}, {4, 4, 1}}});
            const RenderSettings settings{.depth = 1, .volume_statistics = true};
            PathRenderer tracked(device, geometry, prepare_render_resources(device, fog, settings), 2, 2, settings);
            (void)tracked.render_batch(1);
            const auto original = tracked.volume_statistics().queries.intervals;
            auto previous = tracked.rebind_outputs(tracked.make_outputs(1, 1));
            check(previous && original > 0, "absorbing volume produced no interval counts");
            (void)tracked.render_batch(1);
            const auto per_sample = tracked.volume_statistics().queries.intervals;
            check(4 * per_sample == original, "resized output inherited or lost interval counts");
            (void)tracked.render_batch(1);
            check(tracked.volume_statistics().queries.intervals == 2 * per_sample &&
                      previous->volume_statistics().queries.intervals == original,
                  "subsequent batches changed the retired volume counters");
        }
        // Replace every allocation and vary the grid.
        // The interpreter follows the miss path, so its exact reference is
        // the background radiance, independent of the sample sequence.
        for (unsigned pass = 0; pass != 2; ++pass) {
            auto alternate = host;
            if (!pass) {
                alternate.camera.position = {.125f, 0.f, 3.f};
                alternate.materials[0].color = {.125f, .5f, .75f};
                alternate.environment->image.pixels[0] = {4.f, .25f, .125f};
            }
            const auto size = pass ? 2u : 3u;
            PathRenderer rebound(device, upload_geometry(device, alternate),
                                 prepare_render_resources(device, alternate, {}), size, 2, {});
            const auto &compile = rebound.compilation_diagnostics();
            const auto &record = rebound.recording_diagnostics();
            check(compile.program_cache_hit == true && compile.program_cache_lookup_ms.has_value() &&
                      !record.recording_ms && !record.record_validation_ms && !rebound.compile_ms() &&
                      !compile.backend_lowering_ms && !compile.native_pipeline_creation_ms,
                  "rebinding repeated compilation or reported stale timings");
            (void)rebound.render_batch(2);
            const auto film = rebound.film();
            for (unsigned i = 0; i < 2 * size; ++i)
                check(length(film.average(i) - alternate.environment->image.pixels[0]) < 1e-5f,
                      "a reused program retained stale resources or dispatch dimensions");
        }
        // Trilinear and anisotropic sampling record different shader bodies.
        // The per-view tap limit within the anisotropic variant is a buffer value.
        auto textured = host;
        ImageTexture stripes;
        stripes.name = "stripes";
        stripes.image = {2, 1, {{1.f, 1.f, 1.f}, {0.f, 0.f, 0.f}}};
        textured.images.push_back(stripes);
        auto filter_cache_hit = [&](unsigned limit) {
            textured.images[0].max_anisotropy = limit;
            PathRenderer filtered(device, geometry, prepare_render_resources(device, textured, {}), 2, 2, {});
            (void)filtered.render_batch(1);
            return filtered.compilation_diagnostics().program_cache_hit;
        };
        check(filter_cache_hit(1) == false, "image resources reused the untextured program");
        check(filter_cache_hit(8) == false, "anisotropic filtering reused the trilinear program");
        check(filter_cache_hit(4) == true, "per-view tap limit caused unnecessary recompilation");
        check(filter_cache_hit(1) == true, "trilinear program was lost after changing filter modes");
        auto background = environment;
        background.image.pixels[0] = {.125f, .375f, .75f};
        host.camera_environment = background;
        const auto with_background = prepare_render_resources(device, host, {});
        check(with_background.lights.count == resources.lights.count,
              "camera background must not add a light-selection entry");
        PathRenderer separately_lit(device, geometry, with_background, 2, 2, {});
        (void)separately_lit.render_batch(1);
        host.environment.reset();
        const auto background_only = prepare_render_resources(device, host, {});
        check(background_only.lights.count == 0 && background_only.lights.camera_environment.alias.empty(),
              "camera-only background must not build a lighting distribution");
        PathRenderer unlit(device, geometry, background_only, 2, 2, {});
        (void)unlit.render_batch(1);
        const auto primary = separately_lit.film().average(0);
        check(length(primary - background.image.pixels[0]) < 1e-5f && length(primary - unlit.film().average(0)) < 1e-5f,
              "primary rays must see only the separate camera environment, even when there are no lights");
        const auto aov = render_aovs(device, geometry, host.camera, 2, 2);
        check(aov.pixels.size() == 4, "AOV dimensions changed");
        for (const auto &p : aov.pixels)
            check(!p.hit && p.instance_index == ~0u && p.primitive_index == ~0u &&
                      p.t == std::numeric_limits<float>::max() && p.position[0] == 0.f,
                  "primary AOV miss contract changed");
        rejects([&] { (void)render_aovs(device, geometry, host.camera, 0, 2); });
        std::cout << "renderer batch, move, snapshot and primary AOV contracts passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
