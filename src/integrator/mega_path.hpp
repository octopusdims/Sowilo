#pragma once

#include "film/gpu_film.hpp"
#include "core/render_settings.hpp"
#include "core/preparation.hpp"
#include "scene/gpu_scene.hpp"
#include <functional>
#include <memory>
#include <optional>

namespace sowilo {

struct RenderResources;
using SampleObserver = std::function<void(std::uint32_t completed_spp)>;

struct BatchStatistics {
    std::uint32_t first_sample{}, sample_count{}, completed_spp{};
    double cpu_ms{};
    // All batch submissions, including uniform uploads and finite-status readbacks.
    std::optional<double> gpu_ms;
    // Backend enqueue-to-completion time, excluding UI polling and validation.
    double elapsed_ms{};
};

class MegaPathIntegrator {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    MegaPathIntegrator(const runes::Device &, const GpuScene &, const RenderResources &,
                       std::uint32_t width, std::uint32_t height, const RenderSettings &, const PreparationObserver & = {});
    ~MegaPathIntegrator();
    MegaPathIntegrator(MegaPathIntegrator &&) noexcept;
    MegaPathIntegrator &operator=(MegaPathIntegrator &&) noexcept;
    MegaPathIntegrator(const MegaPathIntegrator &) = delete;
    MegaPathIntegrator &operator=(const MegaPathIntegrator &) = delete;
    // One outstanding batch at a time. Completion is published only by poll_batch.
    void submit_batch(std::uint32_t count, runes::ThreadgroupSize group = {8, 8, 1});
    [[nodiscard]] std::optional<BatchStatistics> poll_batch();
    [[nodiscard]] BatchStatistics render_batch(std::uint32_t count,
        runes::ThreadgroupSize group = runes::ThreadgroupSize{8, 8, 1},
        const SampleObserver &on_sample = {});
    [[nodiscard]] std::uint32_t completed_spp() const noexcept;
    // Host time in Device::compile; recording and resource uploads are excluded.
    [[nodiscard]] double compile_ms() const noexcept;
    [[nodiscard]] Film film() const;
    [[nodiscard]] GpuFilmView gpu_film() const;
    [[nodiscard]] Film aov(Aov) const;
};

} // namespace sowilo
