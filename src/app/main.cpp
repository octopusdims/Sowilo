#include "app/device.hpp"
#include "app/film_output.hpp"
#include "app/options.hpp"
#include "app/render.hpp"
#include "core/runes.hpp"
#include "scene/scene.hpp"
#include "scene/spectral_validation.hpp"
#include "scene/sppm_validation.hpp"
#include "sowilo_version.hpp"
#include <chrono>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char **argv) {
    using namespace sowilo;
    const auto start = std::chrono::steady_clock::now();
    CliOptions cli;
    try {
        std::vector<std::string_view> args(argv + 1, argv + argc);
        cli = parse_cli(args);
    } catch (const std::exception &e) {
        std::cerr << "Sowilo: " << e.what() << "\nUse --help for usage.\n";
        return 2;
    }
    try {
        runes::Context context;
        register_native_backends(context, cli.render.cpu_threads);
        switch (cli.command) {
        case Command::Help:
            std::cout << render_usage();
            return 0;
        case Command::HelpAll:
            std::cout << render_usage(true);
            return 0;
        case Command::Version:
            std::cout << "Sowilo " << SOWILO_VERSION << " (" << SOWILO_REVISION
                      << (SOWILO_REVISION_DIRTY ? ", dirty" : "") << ") / Runes " << SOWILO_RUNES_REVISION << '\n';
            return 0;
        case Command::Validate: {
            const auto scene = load_scene(cli.render.scene);
            adopt_scene_render(cli.render, scene);
            if (cli.render.integrator == IntegratorKind::Sppm) validate_sppm_scene(scene, cli.render);
            validate_scene_color_mode(scene, cli.render.color_mode);
            std::size_t triangles = 0;
            for (const auto &mesh : scene.meshes) triangles += mesh.triangles.size();
            std::cout << "Valid Sowilo scene: " << scene.meshes.size() << " meshes, " << triangles
                      << " unique triangles, " << scene.instances.size() << " instances, " << scene.materials.size()
                      << " materials\n";
            return 0;
        }
        case Command::DeviceInfo: {
            const auto device = check_runes(create_backend_device(context, cli.render.backend));
            cli.render.backend = backend_name(device);
            std::cout << "Backend: " << cli.render.backend << "\nDevice: " << device.name()
                      << "\nRay tracing: " << (device.capabilities().ray_tracing ? "available" : "unavailable") << '\n';
            return 0;
        }
        case Command::Render:
            return run_render(
                context, cli.render, std::filesystem::path(SOWILO_PROJECT_ROOT) / "render.log", start,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    } catch (const std::exception &e) {
        std::cerr << "Sowilo: " << e.what() << '\n';
        return 1;
    }
    return 1;
}
