#include "core/numerical_checks.hpp"
#include "core/path.hpp"
#include "film/film.hpp"
#include "film/response.hpp"

#include <tinyexr.h>
#include <stb_image_write.h>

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
    return {static_cast<float>((static_cast<double>(leading.x) + low.x) / spp_),
            static_cast<float>((static_cast<double>(leading.y) + low.y) / spp_),
            static_cast<float>((static_cast<double>(leading.z) + low.z) / spp_)};
}

std::vector<std::uint8_t> display_pixels(const Film &film, ToneSettings settings) {
    const ToneMapper transform{settings};
    std::vector<std::uint8_t> pixels(film.sums().size() * image_rgb_channels);
    for (std::size_t i = 0; i != film.sums().size(); ++i) {
        const Vec3 value = transform.apply(film.average(i));
        const auto base = image_rgb_channels * i;
        pixels[base] = display_byte(value.x);
        pixels[base + 1] = display_byte(value.y);
        pixels[base + 2] = display_byte(value.z);
    }
    return pixels;
}

std::vector<std::uint8_t> diagnostic_pixels(const Film &film) {
    std::vector<std::uint8_t> pixels;
    pixels.reserve(film.sums().size() * image_rgb_channels);
    for (std::size_t i = 0; i < film.sums().size(); ++i) {
        const auto c = film.average(i);
        for (float v : {c.x, c.y, c.z}) pixels.push_back(display_byte(std::clamp(v, 0.f, 1.f)));
    }
    return pixels;
}
void write_png(const std::filesystem::path &path, const Film &film, ToneSettings settings, bool diagnostic) {
    const auto pixels = diagnostic ? diagnostic_pixels(film) : display_pixels(film, settings);
    std::ofstream file(path, std::ios::binary);
    auto write = [](void *context, void *data, int size) {
        static_cast<std::ofstream *>(context)->write(static_cast<const char *>(data), size);
    };
    if (!file || !stbi_write_png_to_func(write, &file, static_cast<int>(film.width()), static_cast<int>(film.height()),
                                         static_cast<int>(image_rgb_channels), pixels.data(),
                                         static_cast<int>(film.width() * image_rgb_channels)))
        throw std::runtime_error("failed to write PNG: " + utf8_path(path));
    file.close();
    if (!file) throw std::runtime_error("failed to write PNG: " + utf8_path(path));
}

void write_exr(const std::filesystem::path &path, const Film &film) {
    std::array<std::vector<float>, image_rgb_channels> planes;
    for (auto &plane : planes) plane.resize(film.sums().size());
    for (std::size_t i = 0; i != film.sums().size(); ++i) {
        const Vec3 value = film.average(i);
        planes[0][i] = value.z;
        planes[1][i] = value.y;
        planes[2][i] = value.x;
    }
    std::array<unsigned char *, image_rgb_channels> images;
    for (unsigned i = 0; i != image_rgb_channels; ++i) images[i] = reinterpret_cast<unsigned char *>(planes[i].data());
    std::array<EXRChannelInfo, image_rgb_channels> channels{};
    channels[0].name[0] = 'B';
    channels[1].name[0] = 'G';
    channels[2].name[0] = 'R';
    std::array<int, image_rgb_channels> types{TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT,
                                              TINYEXR_PIXELTYPE_FLOAT};
    EXRHeader header;
    InitEXRHeader(&header);
    header.num_channels = static_cast<int>(image_rgb_channels);
    header.channels = channels.data();
    header.pixel_types = types.data();
    header.requested_pixel_types = types.data();
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;
    EXRImage image;
    InitEXRImage(&image);
    image.num_channels = static_cast<int>(image_rgb_channels);
    image.images = images.data();
    image.width = static_cast<int>(film.width());
    image.height = static_cast<int>(film.height());
    const char *error = nullptr;
    unsigned char *encoded = nullptr;
    const auto size = SaveEXRImageToMemory(&image, &header, &encoded, &error);
    const std::unique_ptr<unsigned char, decltype(&std::free)> memory(encoded, std::free);
    const std::unique_ptr<const char, decltype(&FreeEXRErrorMessage)> error_message{error, FreeEXRErrorMessage};
    if (!size)
        throw std::runtime_error("failed to encode EXR: " + utf8_path(path) + ": " +
                                 (error ? error : "unknown encoder error"));
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(encoded), static_cast<std::streamsize>(size));
    file.close();
    if (!file) throw std::runtime_error("failed to write EXR: " + utf8_path(path));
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
            const std::array<float, 3> components{rgb.x, rgb.y, rgb.z};
            file.write(reinterpret_cast<const char *>(components.data()), sizeof(components));
        }
    file.close();
}

} // namespace sowilo
