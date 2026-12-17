#pragma once
#include "renderer/batch_statistics.hpp"
#include "film/device_film.hpp"
#include "scene/render_settings.hpp"
#include "scene/upload_geometry.hpp"
#include "core/preparation.hpp"
#include <runes/runtime/diagnostics.hpp>
#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sowilo {
struct RenderResources;
struct SppmKernelDiagnostics {
    std::string name;
    runes::PreparationDiagnostics recording;
    runes::CompilationDiagnostics compilation;
};
struct SppmStatistics {
    std::uint64_t emitted_photons{}, photon_hits{}, buffer_bytes{};
    std::uint64_t submission_count{}, dispatch_count{}, dependency_count{};
    double mean_radius{}, initial_radius{};
    std::uint32_t photons_per_iteration{};
    // GPU intervals within each iteration. Empty if unavailable on the device.
    std::map<std::string, double> stage_ms;
};
class SppmRenderer {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    SppmRenderer(const runes::Device &, const GeometryResources &, const RenderResources &, std::uint32_t width,
                 std::uint32_t height, const RenderSettings &, const PreparationObserver & = {});
    ~SppmRenderer();
    void submit_batch(std::uint32_t count);
    [[nodiscard]] std::optional<BatchStatistics> wait_batch_for(std::chrono::nanoseconds timeout);
    [[nodiscard]] std::uint32_t completed_spp() const noexcept;
    [[nodiscard]] double compile_ms() const noexcept;
    [[nodiscard]] const std::vector<SppmKernelDiagnostics> &diagnostics() const;
    [[nodiscard]] SppmStatistics statistics() const;
    void validate() const;
    [[nodiscard]] std::uint32_t numerical_failure_pixels() const;
    [[nodiscard]] Film film() const;
    [[nodiscard]] DeviceFilmView film_view() const;
};
} // namespace sowilo
