#include "light/prepare_lights.hpp"
#include <array>
#include <iostream>
#include <numbers>

int main() {
    using namespace sowilo;
    try {
        Mesh mesh;
        mesh.vertices = {{{0, 0, 0}}, {{2, 0, 0}}, {{0, 3, 0}}};
        mesh.triangles = {{0, 1, 2}};
        LightSetPreparation builder;
        const auto id = builder.add_instance(mesh, mesh_bounds(mesh), runes::identity_matrix<4>(), {0, 0, 2}, 0, 1);
        builder.add_area_emitter(id, mesh, runes::identity_matrix<4>(), {0, 0, 2}, 0, 1, {.radiance = {1, 1, 1}});
        const std::array lights{AnalyticLight{}};
        auto result = std::move(builder).finish(lights, {});
        const auto near = [](double a, double b) { return std::abs(a - b) < 1e-6; };
        if (id != 0 || result.lights.size() != 2 || result.instance_offsets != std::vector<std::uint32_t>{0} ||
            result.triangle_lights != std::vector<std::uint32_t>{0} ||
            !near(result.triangle_inverse_area.at(0), 1. / 3.) ||
            !near(result.lights[0].power, 3 * std::numbers::pi) ||
            !near(result.lights[1].power, 4 * std::numbers::pi) || result.scene_upper[2] != 2)
            throw std::runtime_error("independent light preparation records, motion bounds or power mismatch");
        std::cout << "Light preparation without scene assembly passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
