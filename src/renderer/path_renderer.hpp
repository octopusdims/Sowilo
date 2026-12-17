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
#include <map>
#include <runes/ir/passes/pipeline.hpp>

namespace sowilo {

struct RenderResources;

// A fresh destination or a retired, read-only accumulation. Its allocations
// are private so a new batch cannot accidentally overwrite a published view.
class PathOutputs {
    friend class PathRenderer;
    struct Storage;
    std::unique_ptr<Storage> storage_;
    explicit PathOutputs(std::unique_ptr<Storage>) noexcept;
    [[nodiscard]] const Storage &completed() const;

  public:
    ~PathOutputs();
    PathOutputs(PathOutputs &&) noexcept;
    PathOutputs &operator=(PathOutputs &&) noexcept;
    PathOutputs(const PathOutputs &) = delete;
    PathOutputs &operator=(const PathOutputs &) = delete;

    [[nodiscard]] std::uint32_t completed_spp() const noexcept;
    [[nodiscard]] DeviceFilmView film_view() const;
    [[nodiscard]] Film film() const;
    [[nodiscard]] Film aov(Aov) const;
    [[nodiscard]] VolumeStatistics volume_statistics() const;
    [[nodiscard]] std::uint32_t numerical_failure_pixels() const;
};

class PathRenderer {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    [[nodiscard]] Impl &active() const;

  public:
    PathRenderer(const runes::Device &, const GeometryResources &, const RenderResources &, std::uint32_t width,
                 std::uint32_t height, const RenderSettings &, const PreparationObserver & = {},
                 runes::ThreadgroupSize group = {8, 8, 1});
    ~PathRenderer();
    PathRenderer(PathRenderer &&) noexcept;
    PathRenderer &operator=(PathRenderer &&) noexcept;
    PathRenderer(const PathRenderer &) = delete;
    PathRenderer &operator=(const PathRenderer &) = delete;
    // Allocate a matching set on this device. Rebinding requires an idle
    // renderer and starts at zero spp. An unpublished set retires as nullopt.
    [[nodiscard]] PathOutputs make_outputs(std::uint32_t width, std::uint32_t height) const;
    [[nodiscard]] std::optional<PathOutputs> rebind_outputs(PathOutputs &&);

    // One outstanding batch at a time. Polling/waiting checks submission errors.
    void submit_batch(std::uint32_t count);
    [[nodiscard]] std::optional<BatchStatistics> poll_batch();
    // Wake on completion or timeout; an unfinished batch returns no result.
    [[nodiscard]] std::optional<BatchStatistics> wait_batch_for(std::chrono::nanoseconds timeout);
    [[nodiscard]] BatchStatistics render_batch(std::uint32_t count);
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
    [[nodiscard]] std::map<std::string, std::uint64_t> manifold_statistics() const;
    [[nodiscard]] Film film() const;
    [[nodiscard]] DeviceFilmView film_view() const;
    [[nodiscard]] Film aov(Aov) const;
};

} // namespace sowilo
