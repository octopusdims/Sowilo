#include "core/numerical_checks.hpp"
#include "core/path.hpp"
#include "film/diagnostic_pixels.hpp"
#include "film/film.hpp"
#include "film/dither.hpp"
#include "film/response.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <bit>
#include <fstream>
#include <locale>
#include <stdexcept>
#include <string>
#include <utility>
#include <memory>

namespace sowilo {
namespace {
std::uint8_t display_byte(float channel) { return static_cast<std::uint8_t>(std::lround(channel * 255.f)); }
} // namespace

Film::Film(std::uint32_t width, std::uint32_t height, std::vector<Vec3> sums, std::uint32_t samples_per_pixel,
           std::vector<Vec3> residuals)
    : width_(width), height_(height), spp_(samples_per_pixel), sums_(std::move(sums)),
      residuals_(std::move(residuals)) {
    if (width == 0 || height == 0 || !within_image_encoder_limits(width, height))
        throw std::invalid_argument("film dimensions must be positive and fit image encoder limits");
    if (spp_ == 0) throw std::invalid_argument("film samples per pixel must be positive");
    if (static_cast<std::uint64_t>(width) * height != sums_.size())
        throw std::invalid_argument("film sum count does not match dimensions");
    if (!residuals_.empty() && residuals_.size() != sums_.size())
        throw std::invalid_argument("film residual count does not match dimensions");
    if constexpr (numerical_checks)
        for (const Vec3 value : sums_)
            if (!finite(value)) throw std::invalid_argument("film sums must be finite");
    if constexpr (numerical_checks)
        for (const Vec3 value : residuals_)
            if (!finite(value)) throw std::invalid_argument("film residuals must be finite");
}

Vec3 Film::residual(std::size_t index) const {
    if (index >= sums_.size()) throw std::out_of_range("film pixel index out of range");
    return residuals_.empty() ? Vec3{} : residuals_[index];
}
Vec3 Film::average(std::size_t index) const {
    const auto leading = sums_.at(index), low = residual(index);
    // Divide the complete pair by the exact integer count. FP32(count) rounds
    // once the render exceeds 2^24 samples and can bias even constant radiance.
    return {static_cast<float>((static_cast<double>(leading[0]) + low[0]) / spp_),
            static_cast<float>((static_cast<double>(leading[1]) + low[1]) / spp_),
            static_cast<float>((static_cast<double>(leading[2]) + low[2]) / spp_)};
}

std::vector<std::uint8_t> display_pixels(const Film &film, ToneSettings settings) {
    const ToneMapper transform{settings};
    std::vector<std::uint8_t> pixels(film.sums().size() * image_rgb_channels);
    for (std::size_t i = 0; i != film.sums().size(); ++i) {
        const Vec3 value = transform.apply(film.average(i));
        const auto base = image_rgb_channels * i;
        const float noise =
            dither::at(static_cast<std::uint32_t>(i % film.width()), static_cast<std::uint32_t>(i / film.width()));
        // Dither in encoded code-value space, once, with a shared RGB threshold.
        // Leave linear Film data and diagnostic/AOV encoding untouched.
        pixels[base] = dither::quantize(value[0], noise);
        pixels[base + 1] = dither::quantize(value[1], noise);
        pixels[base + 2] = dither::quantize(value[2], noise);
    }
    return pixels;
}

std::vector<std::uint8_t> diagnostic_pixels(const Film &film) {
    std::vector<std::uint8_t> pixels;
    pixels.reserve(film.sums().size() * image_rgb_channels);
    for (std::size_t i = 0; i < film.sums().size(); ++i) {
        const auto c = film.average(i);
        for (float v : {c[0], c[1], c[2]}) pixels.push_back(display_byte(std::clamp(v, 0.f, 1.f)));
    }
    return pixels;
}

void write_ppm(const std::filesystem::path &path, const Film &film, ToneSettings settings, bool diagnostic) {
    const auto pixels = diagnostic ? diagnostic_pixels(film) : display_pixels(film, settings);
    std::ofstream file;
    file.imbue(std::locale::classic());
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    file << "P6\n" << film.width() << ' ' << film.height() << "\n255\n";
    file.write(reinterpret_cast<const char *>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    file.close();
}
void write_pfm(const std::filesystem::path &path, const Film &film) {
    std::ofstream file;
    file.imbue(std::locale::classic());
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    file << "PF\n"
         << film.width() << ' ' << film.height() << '\n'
         << (std::endian::native == std::endian::little ? "-1.0\n" : "1.0\n");
    for (auto y = film.height(); y-- > 0;)
        for (std::uint32_t x = 0; x < film.width(); ++x) {
            const auto rgb = film.average(static_cast<std::size_t>(y) * film.width() + x);
            const std::array<float, 3> components{rgb[0], rgb[1], rgb[2]};
            file.write(reinterpret_cast<const char *>(components.data()), sizeof(components));
        }
    file.close();
}

} // namespace sowilo
