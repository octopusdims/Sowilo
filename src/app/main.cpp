#include "app/device.hpp"
#include "app/options.hpp"
#include "app/output_plan.hpp"
#include "app/render.hpp"
#include "core/runes.hpp"
#include "scene/scene.hpp"
#include "sowilo_version.hpp"
#include <chrono>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string_view>
#include <vector>

int main(int argc, char **argv) {
    using namespace sowilo;
    const auto start = std::chrono::steady_clock::now();
    CliOptions cli;
    std::optional<OutputPlan> output;
    try {
        std::vector<std::string_view> args(argv + 1, argv + argc);
        cli = parse_cli(args);
        if (cli.command == Command::Render)
            output = plan_outputs(cli.render, std::filesystem::path(SOWILO_PROJECT_ROOT) / "render.log");
    } catch (const std::exception &e) {
        std::cerr << "Sowilo: " << e.what() << "\nUse --help for usage.\n";
        return 2;
    }
    try {
        runes::Context context;
        register_native_backends(context);
        if (cli.command == Command::Render || cli.command == Command::DeviceInfo)
            cli.render.backend = select_backend(context, cli.render.backend);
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
            std::size_t triangles = 0;
            for (const auto &mesh : scene.meshes) triangles += mesh.triangles.size();
            std::cout << "Valid Sowilo scene: " << scene.meshes.size() << " meshes, " << triangles
                      << " unique triangles, " << scene.instances.size() << " instances, " << scene.materials.size()
                      << " materials\n";
            return 0;
        }
        case Command::DeviceInfo: {
            const auto device = check_gpu(create_backend_device(context, cli.render.backend));
            std::cout << "Backend: " << cli.render.backend << "\nDevice: " << device.name()
                      << "\nHardware ray tracing: " << (device.capabilities().ray_tracing ? "available" : "unavailable")
                      << '\n';
            return 0;
        }
        case Command::Render:
            return run_render(
                context, cli.render, *output, start,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    } catch (const std::exception &e) {
        std::cerr << "Sowilo: " << e.what() << '\n';
        return 1;
    }
    return 1;
}
