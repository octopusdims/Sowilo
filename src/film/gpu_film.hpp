#pragma once
#include "film/film.hpp"
#include <runes/runtime/device.hpp>
#include <memory>

namespace sowilo {
class GpuFilmPublication;
class Display;
// Retains GPU storage, but is a view rather than a snapshot. Producer updates,
// download and display must be serialized. The next batch invalidates old views.
class GpuFilmView {
    struct Validity {
        bool valid{true};
    };
    runes::Buffer<runes::float3> sums_;
    runes::Buffer<runes::float3> residuals_;
    runes::Buffer<std::uint32_t> numerical_status_;
    std::shared_ptr<Validity> validity_;
    std::uint32_t width_{}, height_{}, spp_{};
    GpuFilmView(runes::Buffer<runes::float3>, std::shared_ptr<Validity>, std::uint32_t, std::uint32_t, std::uint32_t,
                runes::Buffer<std::uint32_t>, runes::Buffer<runes::float3>);
    void require_valid() const;
    friend class GpuFilmPublication;
    friend class Display;
    friend class FilmStatistics;

  public:
    GpuFilmView() = default;
    void validate_numerics() const;
    // An independently owned, immutable upload, useful for displaying CPU films.
    [[nodiscard]] static GpuFilmView upload(const runes::Device &, const Film &);
    // Completion and storage lifetime; numerical diagnostics are optional.
    [[nodiscard]] bool valid() const noexcept { return validity_ && validity_->valid; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] std::uint32_t samples_per_pixel() const noexcept { return spp_; }
    [[nodiscard]] Film download() const;
};
// One producer owns publication for fixed storage. It must invalidate before
// writing, and publish only after externally verified successful completion.
// Calls and reads must be serialized; the last published view survives its owner.
class GpuFilmPublication {
    GpuFilmView film_;
public:
    GpuFilmPublication() = default;
    // Residuals are required for the same view to work with GPU display.
    // An uncompensated producer supplies an explicit zero plane.
    GpuFilmPublication(runes::Buffer<runes::float3> sums, runes::Buffer<runes::float3> residuals,
                       std::uint32_t width, std::uint32_t height, runes::Buffer<std::uint32_t> status = {});
    GpuFilmPublication(const GpuFilmPublication &) = delete;
    GpuFilmPublication &operator=(const GpuFilmPublication &) = delete;
    GpuFilmPublication(GpuFilmPublication &&) = default;
    GpuFilmPublication &operator=(GpuFilmPublication &&) = default;
    void invalidate() noexcept;
    void publish_completed(std::uint32_t samples_per_pixel);
    [[nodiscard]] GpuFilmView view() const;
};
} // namespace sowilo
