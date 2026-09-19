#pragma once

#include "core/math.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace sowilo {

// Rows run from top to bottom. The imported GPU values are sums, never averages.
class Film {
public:
    Film(std::uint32_t width, std::uint32_t height, std::vector<Vec3> sums,
         std::uint32_t samples_per_pixel);
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
    [[nodiscard]] std::uint32_t height() const noexcept { return height_; }
    [[nodiscard]] std::uint32_t samples_per_pixel() const noexcept { return spp_; }
    [[nodiscard]] std::span<const Vec3> sums() const noexcept { return sums_; }
    [[nodiscard]] Vec3 average(std::size_t index) const;
private:
    std::uint32_t width_, height_, spp_;
    std::vector<Vec3> sums_;
};

// Exposure in stops, nonnegative display clamp, Reinhard, then exact sRGB transfer.
// EXR preserves the linear average without display exposure. GPU preview uses Display with a
// maximum one-code-value tolerance; file output keeps these CPU helpers.
[[nodiscard]] Vec3 display_rgb(Vec3 linear, float exposure_ev = 0.f);
[[nodiscard]] std::vector<std::uint8_t> display_pixels(const Film &, float exposure_ev = 0.f);
void write_exr(const std::filesystem::path &, const Film &);
void write_png(const std::filesystem::path &, const Film &, float exposure_ev = 0.f, bool diagnostic = false);
void write_ppm(const std::filesystem::path &, const Film &, float exposure_ev = 0.f, bool diagnostic = false);
void write_pfm(const std::filesystem::path &, const Film &);

} // namespace sowilo
