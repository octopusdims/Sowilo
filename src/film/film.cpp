#include "film/film.hpp"

#include <tinyexr.h>
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <bit>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace sowilo {
namespace {
double exposure_scale(float ev) {
    const double scale = std::exp2(static_cast<double>(ev));
    if (!std::isfinite(ev) || !std::isfinite(scale) || scale == 0.)
        throw std::invalid_argument("exposure must have a finite, positive scale");
    return scale;
}
float display_channel(float value, double scale) {
    const double exposed = std::max(0., static_cast<double>(value)) * scale;
    // Divide before multiplying to avoid overflowing for very large finite exposures.
    const double mapped = exposed == 0. ? 0. : 1. / (1. + 1. / exposed);
    return static_cast<float>(mapped <= .0031308 ? 12.92 * mapped
        : 1.055 * std::pow(mapped, 1. / 2.4) - .055);
}
Vec3 display_scaled(Vec3 value, double scale) {
    if (!finite(value)) throw std::invalid_argument("display input must be finite");
    return {display_channel(value.x, scale), display_channel(value.y, scale), display_channel(value.z, scale)};
}
} // namespace

Film::Film(std::uint32_t width, std::uint32_t height, std::vector<Vec3> sums,
           std::uint32_t samples_per_pixel)
    : width_(width), height_(height), spp_(samples_per_pixel), sums_(std::move(sums)) {
    if (width == 0 || height == 0 || width > std::numeric_limits<int>::max() / 3 ||
        height > std::numeric_limits<int>::max())
        throw std::invalid_argument("film dimensions must be positive and fit image encoder limits");
    if (spp_ == 0) throw std::invalid_argument("film samples per pixel must be positive");
    if (static_cast<std::uint64_t>(width) * height != sums_.size())
        throw std::invalid_argument("film sum count does not match dimensions");
    for (const Vec3 value : sums_)
        if (!finite(value)) throw std::invalid_argument("film sums must be finite");
}

Vec3 Film::average(std::size_t index) const {
    return sums_.at(index) / static_cast<float>(spp_);
}

Vec3 display_rgb(Vec3 linear, float exposure_ev) {
    return display_scaled(linear, exposure_scale(exposure_ev));
}

std::vector<std::uint8_t> display_pixels(const Film &film, float exposure_ev) {
    const double scale = exposure_scale(exposure_ev);
    std::vector<std::uint8_t> pixels(film.sums().size() * 3);
    for (std::size_t i = 0; i != film.sums().size(); ++i) {
        const Vec3 value = display_scaled(film.average(i), scale);
        pixels[3 * i] = static_cast<std::uint8_t>(std::lround(value.x * 255.f));
        pixels[3 * i + 1] = static_cast<std::uint8_t>(std::lround(value.y * 255.f));
        pixels[3 * i + 2] = static_cast<std::uint8_t>(std::lround(value.z * 255.f));
    }
    return pixels;
}

void write_png(const std::filesystem::path &path, const Film &film, float exposure_ev) {
    const auto pixels = display_pixels(film, exposure_ev);
    if (!stbi_write_png(path.string().c_str(), static_cast<int>(film.width()), static_cast<int>(film.height()),
                        3, pixels.data(), static_cast<int>(film.width() * 3)))
        throw std::runtime_error("failed to write PNG: " + path.string());
}

void write_exr(const std::filesystem::path &path, const Film &film) {
    std::array<std::vector<float>, 3> planes;
    for (auto &plane : planes) plane.resize(film.sums().size());
    for (std::size_t i = 0; i != film.sums().size(); ++i) {
        const Vec3 value = film.average(i);
        planes[0][i] = value.z; planes[1][i] = value.y; planes[2][i] = value.x;
    }
    std::array<unsigned char *, 3> images;
    for (unsigned i = 0; i != 3; ++i) images[i] = reinterpret_cast<unsigned char *>(planes[i].data());
    std::array<EXRChannelInfo, 3> channels{};
    channels[0].name[0] = 'B'; channels[1].name[0] = 'G'; channels[2].name[0] = 'R';
    std::array<int, 3> types{TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT};
    EXRHeader header; InitEXRHeader(&header);
    header.num_channels = 3; header.channels = channels.data();
    header.pixel_types = types.data(); header.requested_pixel_types = types.data();
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;
    EXRImage image; InitEXRImage(&image);
    image.num_channels = 3; image.images = images.data();
    image.width = static_cast<int>(film.width()); image.height = static_cast<int>(film.height());
    const char *error = nullptr;
    const int result = SaveEXRImageToFile(&image, &header, path.string().c_str(), &error);
    std::string message = error ? error : "unknown encoder error";
    if (error) FreeEXRErrorMessage(error);
    if (result != TINYEXR_SUCCESS) throw std::runtime_error("failed to write EXR: " + path.string() + ": " + message);
}

void write_ppm(const std::filesystem::path &path, const Film &film, float exposure_ev) {
    const auto pixels = display_pixels(film, exposure_ev);
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    file << "P6\n" << film.width() << ' ' << film.height() << "\n255\n";
    file.write(reinterpret_cast<const char *>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    file.close();
}
void write_pfm(const std::filesystem::path &path, const Film &film) {
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    file << "PF\n" << film.width() << ' ' << film.height() << '\n'
         << (std::endian::native == std::endian::little ? "-1.0\n" : "1.0\n");
    for (auto y = film.height(); y-- > 0;) for (std::uint32_t x = 0; x < film.width(); ++x) {
        const auto rgb = film.average(static_cast<std::size_t>(y) * film.width() + x);
        const std::array<float, 3> components{rgb.x, rgb.y, rgb.z};
        file.write(reinterpret_cast<const char *>(components.data()), sizeof(components));
    }
    file.close();
}

} // namespace sowilo
