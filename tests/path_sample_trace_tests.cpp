#include "geometry/mesh.hpp"
#include "integrator/path_tracing.hpp"
#include "renderer/resources.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "test_device.hpp"
#include <iostream>

namespace {
using namespace sowilo;
using namespace runes;
using test::require;
constexpr std::array<std::string_view, 9> events{
    "shutter", "jitter", "lens", "bounce", "cutout", "volume", "material-mix", "coating-evaluate", "coating-scatter"};
unsigned event_id(std::string_view name) {
    for (unsigned i = 0; i != events.size(); ++i)
        if (events[i] == name) return i;
    if (name == "emission-connection") return 9;
    if (name == "wavelength") return 10;
    throw std::runtime_error("unlabelled sampler draw");
}
void check(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}
HostScene plane() {
    HostScene host;
    host.camera = {{0, 0, 2}, {0, 0, 0}, {0, 1, 0}, 30.f};
    host.meshes.push_back(make_quad_mesh({-100, -100, 0}, {100, -100, 0}, {100, 100, 0}, {-100, 100, 0}));
    host.materials.push_back(Material{.kind = MaterialKind::Matte});
    host.instances.push_back(Instance{});
    return host;
}
using Trace = std::vector<unsigned>;
void append(Trace &trace, unsigned event, unsigned count) { trace.insert(trace.end(), count, event); }
void run_trace(Device &device, const HostScene &host, bool native, const Trace &expected, const char *name,
               ColorMode mode = ColorMode::Rgb, SamplerKind sampler = SamplerKind::Independent) {
    const RenderSettings settings{.seed = 12345, .depth = 1, .sampler = sampler, .color_mode = mode};
    const unsigned sample = mode == ColorMode::Spectral ? 5u : 0u;
    auto resources = prepare_render_resources(device, host, settings);
    const auto scene = native ? upload_scene(device, host) : upload_geometry(device, host);
    auto sums = require(device.create_buffer<float3>(std::vector<float3>(1)));
    path_tracing::PathContext context{scene, resources, settings};
    auto residuals = require(device.create_buffer<float3>(std::vector<float3>(1)));
    context.outputs.invalid_pixels = require(device.create_buffer<unsigned>(std::vector<unsigned>(1)));
    auto result = device.create_buffer<uint2>(129);
    const auto &cam = resources.camera_settings;
    path_tracing::PathArgs args{sums, residuals, resources.camera, cam.velocity,
                                {cam.shutter_open, cam.shutter_close - cam.shutter_open}};
    Kernel2D kernel = [context](path_tracing::PathView view, BufferWrite<uint2> out, UInt2 batch) {
        Var<unsigned> count = 0u;
        auto observed = context;
        observed.sample_observer = [&](std::string_view event, UInt raw) {
            if_(count.load() < 128u, [&] { out.write(count.load() + 1u, make_uint2(UInt{event_id(event)}, raw)); });
            count.store(count.load() + 1u);
        };
        path_tracing::trace_paths(observed, view, batch);
        out.write(0u, make_uint2(count.load(), UInt{0u}));
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(args, result, uint2{sample, 1}), DispatchSize::two(1, 1)));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(result.download());
    check(actual[0][0] == expected.size(), std::string(name) + " draw count: " + std::to_string(actual[0][0]) +
                                               " expected " + std::to_string(expected.size()));
    sampling::Pcg32 reference{12345, 0, sample};
    for (unsigned i = 0; i < expected.size(); ++i) {
        check(actual[i + 1][0] == expected[i], std::string(name) + " event order at " + std::to_string(i));
        const auto word =
            sampler == SamplerKind::Sobol ? sampling::sobol_word(12345, 0, sample, i) : reference.next_u32();
        check(actual[i + 1][1] == word, std::string(name) + " random word at " + std::to_string(i));
    }
    std::cout << name << ": " << expected.size() << " exact events and words\n";
}
void empty_proposal(Device &device) {
    const auto volumes = upload_compact_volumes(device, {}, {});
    auto output = device.create_buffer<unsigned>(2);
    Kernel1D kernel = [volumes](BufferWrite<unsigned> out) {
        Var<unsigned> source = 37u, invalid = 0u;
        const auto proposal =
            sowilo::dsl::volume::sample_emission_direction(volumes, Float3{float3{}}, source, invalid);
        out.write(0u, source.load());
        out.write(1u, cast<unsigned>(proposal.valid.load()) | invalid.load());
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    auto state = 37u;
    for (unsigned i = 0; i < 4; ++i) (void)sampling::pcg_step(state);
    const auto result = require(output.download());
    check(result[0] == state && result[1] == 0u, "empty proposal must consume four child draws");
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        auto device = test::device(backend);
        auto host = plane();
        Trace camera;
        append(camera, 1, 2);
        append(camera, 3, 8);
        run_trace(device, host, false, camera, "zero shutter pinhole");
        host.camera.shutter_close = 1.f;
        host.camera.lens_radius = .01f;
        host.camera.focal_distance = 2.f;
        camera.clear();
        append(camera, 0, 1);
        append(camera, 1, 2);
        append(camera, 2, 2);
        append(camera, 3, 8);
        run_trace(device, host, false, camera, "shutter and thin lens");
        auto spectral_camera = camera;
        spectral_camera.insert(spectral_camera.begin() + 5, 10);
        run_trace(device, host, false, spectral_camera, "spectral independent shutter and lens", ColorMode::Spectral);
        run_trace(device, host, false, spectral_camera, "spectral Sobol shutter and lens", ColorMode::Spectral,
                  SamplerKind::Sobol);
        host.media.push_back(Medium{.kind = MediumKind::Homogeneous, .sigma_a = {.1f, .1f, .1f}});
        host.volumes.push_back(Volume{.bounds = {{10, 10, 10}, {11, 11, 11}}});
        append(camera, 5, 2);
        run_trace(device, host, false, camera, "nonempty volume");
        append(spectral_camera, 5, 2);
        run_trace(device, host, false, spectral_camera, "spectral independent nonempty volume", ColorMode::Spectral);
        run_trace(device, host, false, spectral_camera, "spectral Sobol nonempty volume", ColorMode::Spectral,
                  SamplerKind::Sobol);
        empty_proposal(device);
        if (backend != "interpreter") {
            host = plane();
            host.materials.push_back(Material{.kind = MaterialKind::Mix, .first_material = 0, .second_material = 0});
            host.materials.push_back(Material{.kind = MaterialKind::CoatedDiffuse});
            host.instances[0].material_index = 1;
            host.textures.push_back(TextureNode{
                .value_type = TextureValue::Float, .operation = TextureOperation::Constant, .value = {1, 1, 1}});
            host.materials[1].alpha_texture = FloatTextureRef{0};
            host.media.push_back(Medium{.kind = MediumKind::Homogeneous, .emission = {1, 1, 1}});
            host.volumes.push_back(Volume{.bounds = {{10, 10, 10}, {11, 11, 11}}});
            Trace surface;
            append(surface, 1, 2);
            append(surface, 3, 8);
            append(surface, 4, 2);
            append(surface, 5, 2);
            append(surface, 6, 1);
            append(surface, 7, 1);
            append(surface, 9, 1);
            append(surface, 8, 1);
            append(surface, 3, 8);
            append(surface, 4, 2);
            append(surface, 5, 2);
            run_trace(device, host, true, surface, "mix coating cutout and emission");
            auto spectral_surface = surface;
            spectral_surface.insert(spectral_surface.begin() + 2, 10);
            run_trace(device, host, true, spectral_surface, "spectral mix coating cutout and emission",
                      ColorMode::Spectral);
            host.materials[2].kind = MaterialKind::Layered;
            host.materials[2].interfaces = {0};
            host.materials[1].first_material = host.materials[1].second_material = 2;
            run_trace(device, host, true, surface, "mix layered cutout and emission");
            host.materials.push_back(Material{.kind = MaterialKind::Interface});
            Instance boundary{.mesh_index = 0, .material_index = 3, .medium_interface = MediumInterface{}};
            boundary.object_to_world(2, 3) = 1.f;
            boundary.world_to_object(2, 3) = -1.f;
            host.instances.push_back(boundary);
            // Crossing the null boundary consumes a complete loop without a real bounce.
            surface.insert(surface.begin() + 2, {3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5});
            // The reflected ray crosses the same interface again on its way out.
            append(surface, 3, 8);
            append(surface, 4, 2);
            append(surface, 5, 2);
            run_trace(device, host, true, surface, "null boundary preserves dimensions and depth");
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
