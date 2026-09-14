#pragma once
#include "scene/gpu_scene.hpp"
#include "integrator/mega_path.hpp"

namespace sowilo {
// Owns uploaded scene state and the active integrator. Scene loading and display
// remain app responsibilities; this facade is also usable by headless tests.
class Renderer {
    GpuScene scene_;
    MegaPathIntegrator integrator_;
public:
    Renderer(const runes::Device &device, const HostScene &scene, std::uint32_t width,
             std::uint32_t height, std::uint32_t seed, std::uint32_t depth)
        : scene_{upload_scene(device, scene)}, integrator_{device, scene, scene_, width, height, seed, depth} {}
    [[nodiscard]] double scene_upload_build_ms() const { return scene_.upload_build_ms; }
    [[nodiscard]] double as_build_ms() const { return scene_.as_build_ms; }
    [[nodiscard]] double compile_ms() const { return integrator_.compile_ms(); }
    [[nodiscard]] BatchStatistics render_batch(std::uint32_t count) { return integrator_.render_batch(count); }
    [[nodiscard]] std::uint32_t completed_spp() const { return integrator_.completed_spp(); }
    [[nodiscard]] Film film() const { return integrator_.film(); }
};
} // namespace sowilo
