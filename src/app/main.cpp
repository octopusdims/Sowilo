#include <cstdlib>
#include <exception>
#include <iostream>
#include <string_view>
#include <runes/runtime.hpp>
#include "scene/scene.hpp"
#ifdef SOWILO_HAS_VULKAN
#include <runes/vulkan.hpp>
#endif
#ifdef SOWILO_HAS_METAL
#include <runes/metal.hpp>
#endif

namespace {
void help() {
    std::cout << "Sowilo — a path tracer built with Runes\n"
                 "Usage: sowilo --help | --version | --device-info --backend vulkan|metal\n"
                 "       sowilo --validate scene.json\n"
                 "Validate a scene or inspect the selected GPU device.\n";
}

std::expected<runes::Device, runes::Error> create_device(std::string_view backend) {
#ifdef SOWILO_HAS_VULKAN
    if (backend == "vulkan") {
        return runes::vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr});
    }
#endif
#ifdef SOWILO_HAS_METAL
    if (backend == "metal") { return runes::metal::create_device(); }
#endif
    return std::unexpected(runes::Error{.code = runes::ErrorCode::backend_unavailable,
        .message = "requested backend was not built"});
}
}

int main(int argc, char **argv) {
    try {
        if (argc == 1 || (argc == 2 && std::string_view{argv[1]} == "--help")) {
            help();
            return 0;
        }
        if (argc == 2 && std::string_view{argv[1]} == "--version") {
            std::cout << "Sowilo " << SOWILO_VERSION << " / Runes " << SOWILO_RUNES_REVISION << '\n';
            return 0;
        }
        if (argc == 3 && std::string_view{argv[1]} == "--validate") {
            const auto scene = sowilo::load_scene(argv[2]);
            std::size_t triangles = 0;
            for (const auto &mesh : scene.meshes) { triangles += mesh.triangles.size(); }
            std::cout << "Valid Sowilo scene: " << scene.meshes.size() << " meshes, "
                      << triangles << " unique triangles, " << scene.instances.size() << " instances, "
                      << scene.materials.size() << " materials\n";
            return 0;
        }
        if (argc == 4 && std::string_view{argv[1]} == "--device-info" &&
            std::string_view{argv[2]} == "--backend") {
            auto device = create_device(argv[3]);
            if (!device) { std::cerr << device.error().describe() << '\n'; return 1; }
            std::cout << "Backend: " << argv[3] << "\nDevice: " << device->name() << '\n';
            std::cout << "Hardware ray tracing: " << (device->capabilities().ray_tracing ? "available" : "unavailable") << '\n';
            return 0;
        }
        std::cerr << "Invalid arguments. Use sowilo --help.\n";
        return 2;
    } catch (const std::exception &error) {
        std::cerr << "Sowilo: " << error.what() << '\n';
        return 1;
    }
}
