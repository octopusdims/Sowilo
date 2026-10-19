#include "core/path.hpp"
#include "film/diagnostic_pixels.hpp"
#include "film/film.hpp"
#include "film/response.hpp"

#include <tinyexr.h>
#include <stb_image_write.h>

#include <array>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sowilo {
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
        planes[0][i] = value[2];
        planes[1][i] = value[1];
        planes[2][i] = value[0];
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
} // namespace sowilo
