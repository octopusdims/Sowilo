#pragma once

#include "film/gpu_film.hpp"
#include "core/render_settings.hpp"
#include "core/preparation.hpp"
#include "scene/gpu_scene.hpp"
#include "core/render_statistics.hpp"
#include <memory>
#include <optional>
#include <chrono>
#include <runes/ir/pipeline.hpp>

namespace sowilo {

struct RenderResources;
struct SmsStatistics {
    std::uint64_t dispatches{}, queue_capacity_bytes{}, inverse_jobs{}, inverse_trials{}, maximum_trials{};
    // Dispatches whose downloaded flags request another inverse-probability batch.
    // Unlike the job statistics above, this covers all image tiles in the session.
    std::uint64_t inverse_resume_dispatches{};
    std::uint32_t completed_image_rows{};
};

class MegaPathIntegrator {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    [[nodiscard]] Impl &active() const;
    [[nodiscard]] Film download_film(const runes::Buffer<runes::float3> &, const runes::Buffer<runes::float3> &) const;

  public:
    MegaPathIntegrator(const runes::Device &, const GpuScene &, const RenderResources &, std::uint32_t width,
                       std::uint32_t height, const RenderSettings &, const PreparationObserver & = {},
                       std::uint32_t sms_queue_budget_bytes = 64u * 1024u * 1024u);
    ~MegaPathIntegrator();
    MegaPathIntegrator(MegaPathIntegrator &&) noexcept;
    MegaPathIntegrator &operator=(MegaPathIntegrator &&) noexcept;
    MegaPathIntegrator(const MegaPathIntegrator &) = delete;
    MegaPathIntegrator &operator=(const MegaPathIntegrator &) = delete;
    // One outstanding batch at a time. Polling/waiting checks submission errors.
    void submit_batch(std::uint32_t count, runes::ThreadgroupSize group = {8, 8, 1});
    [[nodiscard]] std::optional<BatchStatistics> poll_batch();
    // Wake on completion or timeout; an unfinished batch returns no result.
    [[nodiscard]] std::optional<BatchStatistics> wait_batch_for(std::chrono::nanoseconds timeout);
    [[nodiscard]] BatchStatistics render_batch(std::uint32_t count,
                                               runes::ThreadgroupSize group = runes::ThreadgroupSize{8, 8, 1});
    bool cancel_pending_batch();
    // Inverse counts cover the final image strip of the latest completed batch.
    // The queue budget has a minimum allocation of one full image row.
    // During a pending batch only host counters and completed rows are returned.
    // Dispatches cover the session.
    [[nodiscard]] SmsStatistics sms_statistics() const;
    [[nodiscard]] std::uint32_t completed_spp() const noexcept;
    // Host time in Device::compile; recording and resource uploads are excluded.
    [[nodiscard]] double compile_ms() const noexcept;
    [[nodiscard]] const runes::ir::PreparationDiagnostics &recording_diagnostics() const;
    [[nodiscard]] const runes::ir::CompilationDiagnostics &compilation_diagnostics() const;
    // In checks-enabled builds, read status and reject numerical failures.
    // Host exports also enforce that setting; preview never reads status.
    void validate() const;
    // Explicit readback of pixels with at least one numerical failure.
    // Returns zero without a readback when numerical checks are compiled out.
    [[nodiscard]] std::uint32_t numerical_failure_pixels() const;
    [[nodiscard]] VolumeStatistics volume_statistics() const;
    [[nodiscard]] Film film() const;
    [[nodiscard]] GpuFilmView gpu_film() const;
    [[nodiscard]] Film aov(Aov) const;
};

} // namespace sowilo
