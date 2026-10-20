#pragma once

#include "core/math.hpp"
#include "film/tone_mapping.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace sowilo {

// Rows run from top to bottom. Device imports are leading sums plus optional
// compensation, never averages. sums() exposes the leading FP32 component.
class Film {
  public:
    Film(std::uint32_t width, std::uint32_t height, std::vector<Vec3> sums, std::uint32_t samples_per_pixel,
         std::vector<Vec3> residuals = {});
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] std::uint32_t samples_per_pixel() const noexcept { return spp_; }
    [[nodiscard]] std::span<const Vec3> sums() const noexcept { return sums_; }
    [[nodiscard]] std::span<const Vec3> residuals() const noexcept { return residuals_; }
    [[nodiscard]] Vec3 residual(std::size_t index) const;
    [[nodiscard]] Vec3 average(std::size_t index) const;

  private:
    std::uint32_t width_, height_, spp_;
    std::vector<Vec3> sums_;
    std::vector<Vec3> residuals_;
};

// Resolve sums, apply the display transform, then blue-noise dither and quantize
// once to 8 bits. PNG/PPM and preview share a fixed, pixel-anchored RGB threshold.
// Device preview uses the same contract with a maximum one-code-value tolerance.
[[nodiscard]] std::vector<std::uint8_t> display_pixels(const Film &, ToneSettings = {});
void write_exr(const std::filesystem::path &, const Film &);
void write_png(const std::filesystem::path &, const Film &, ToneSettings = {}, bool diagnostic = false);
void write_ppm(const std::filesystem::path &, const Film &, ToneSettings = {}, bool diagnostic = false);
void write_pfm(const std::filesystem::path &, const Film &);

} // namespace sowilo
