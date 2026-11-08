#pragma once

#include <runes/runtime/diagnostics.hpp>
#include "film/device_film.hpp"
#include "scene/render_settings.hpp"
#include "core/preparation.hpp"
#include "scene/upload_geometry.hpp"
#include "integrator/statistics.hpp"
#include "renderer/batch_statistics.hpp"
#include <memory>
#include <optional>
#include <chrono>
#include <array>
#include <runes/ir/passes/pipeline.hpp>

namespace sowilo {

struct RenderResources;
class PathRenderer {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    [[nodiscard]] Impl &active() const;
    [[nodiscard]] Film download_film(const runes::Buffer<runes::float3> &, const runes::Buffer<runes::float3> &) const;

  public:
    PathRenderer(const runes::Device &, const GeometryResources &, const RenderResources &, std::uint32_t width,
                       std::uint32_t height, const RenderSettings &, const PreparationObserver & = {});
    ~PathRenderer();
    PathRenderer(PathRenderer &&) noexcept;
    PathRenderer &operator=(PathRenderer &&) noexcept;
    PathRenderer(const PathRenderer &) = delete;
    PathRenderer &operator=(const PathRenderer &) = delete;
    // One outstanding batch at a time. Polling/waiting checks submission errors.
    void submit_batch(std::uint32_t count, runes::ThreadgroupSize group = {8, 8, 1});
    [[nodiscard]] std::optional<BatchStatistics> poll_batch();
    // Wake on completion or timeout; an unfinished batch returns no result.
    [[nodiscard]] std::optional<BatchStatistics> wait_batch_for(std::chrono::nanoseconds timeout);
    [[nodiscard]] BatchStatistics render_batch(std::uint32_t count,
                                               runes::ThreadgroupSize group = runes::ThreadgroupSize{8, 8, 1});
    [[nodiscard]] std::uint32_t completed_spp() const noexcept;
    // Host time in Device::compile; recording and resource uploads are excluded.
    [[nodiscard]] double compile_ms() const noexcept;
    [[nodiscard]] const runes::PreparationDiagnostics &recording_diagnostics() const;
    [[nodiscard]] const runes::CompilationDiagnostics &compilation_diagnostics() const;
    // In checks-enabled builds, read status and reject numerical failures.
    // Host exports also enforce that setting; preview never reads status.
    void validate() const;
    // Explicit readback of pixels with at least one numerical failure.
    // Returns zero without a readback when numerical checks are compiled out.
    [[nodiscard]] std::uint32_t numerical_failure_pixels() const;
    [[nodiscard]] VolumeStatistics volume_statistics() const;
    [[nodiscard]] Film film() const;
    [[nodiscard]] DeviceFilmView film_view() const;
    [[nodiscard]] Film aov(Aov) const;
};

} // namespace sowilo
