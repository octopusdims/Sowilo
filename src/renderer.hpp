#pragma once
#include "scene/gpu_scene.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"

namespace sowilo {
// Owns uploaded scene state and the active integrator. Scene loading and display
// remain app responsibilities; this facade is also usable by headless tests.
class Renderer {
    GpuScene scene_;
    RenderResources resources_;
    MegaPathIntegrator integrator_;
public:
    Renderer(const runes::Device &device, const HostScene &scene, std::uint32_t width,
             std::uint32_t height, std::uint64_t seed, std::uint32_t depth)
        : Renderer(device, scene, width, height, RenderSettings{seed, depth}) {}
    Renderer(const runes::Device &device, const HostScene &scene, std::uint32_t width,
             std::uint32_t height, const RenderSettings &settings, const PreparationObserver &observer = {}, StartupMetrics *metrics = nullptr)
        : scene_{[&] { PreparationPhase phase{observer,"upload_scene_and_build"}; return upload_scene(device,scene,metrics); }()},
          resources_{prepare_render_resources(device, scene, settings, observer,metrics)},
          integrator_{device, scene_, resources_, width, height, settings, observer} {}
    [[nodiscard]] double scene_upload_build_ms() const { return scene_.upload_build_ms; }
    [[nodiscard]] double as_build_ms() const { return scene_.as_build_ms; }
    [[nodiscard]] double compile_ms() const { return integrator_.compile_ms(); }
    void validate() const { integrator_.validate(); }
    [[nodiscard]] std::uint32_t numerical_failure_pixels() const { return integrator_.numerical_failure_pixels(); }
    [[nodiscard]] VolumeStatistics volume_statistics() const { return integrator_.volume_statistics(); }
    void submit_batch(std::uint32_t count) { integrator_.submit_batch(count); }
    [[nodiscard]] std::optional<BatchStatistics> poll_batch() { return integrator_.poll_batch(); }
    [[nodiscard]] std::optional<BatchStatistics> wait_batch_for(std::chrono::nanoseconds timeout) {
        return integrator_.wait_batch_for(timeout);
    }
    [[nodiscard]] BatchStatistics render_batch(std::uint32_t count) {
        return integrator_.render_batch(count);
    }
    [[nodiscard]] std::uint32_t completed_spp() const { return integrator_.completed_spp(); }
    [[nodiscard]] Film film() const { return integrator_.film(); }
    [[nodiscard]] GpuFilmView gpu_film() const { return integrator_.gpu_film(); }
    [[nodiscard]] Film aov(Aov kind) const { return integrator_.aov(kind); }
};
} // namespace sowilo
