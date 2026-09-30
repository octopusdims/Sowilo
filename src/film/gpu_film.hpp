#pragma once
#include "film/film.hpp"
#include <runes/runtime/device.hpp>
#include <memory>

namespace sowilo {
class MegaPathIntegrator;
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
    void validate_numerics() const;
    friend class MegaPathIntegrator;
    friend class Display;

  public:
    GpuFilmView() = default;
    // An independently owned, immutable upload, useful for displaying CPU films.
    [[nodiscard]] static GpuFilmView upload(const runes::Device &, const Film &);
    // Completion and storage lifetime; numerical diagnostics are optional.
    [[nodiscard]] bool valid() const noexcept { return validity_ && validity_->valid; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] std::uint32_t samples_per_pixel() const noexcept { return spp_; }
    [[nodiscard]] Film download() const;
};
} // namespace sowilo
