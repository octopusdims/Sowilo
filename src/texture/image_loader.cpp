#include "texture/image_loader.hpp"
#include "light/environment_image_loader.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>
#include <tinyexr.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>

namespace sowilo {
namespace {
[[noreturn]] void fail(const std::string &where, const std::string &message) {
    throw SceneError(where + ": " + message);
}
std::string location(const std::filesystem::path &path) {
    const auto utf8 = path.generic_u8string();
    return {utf8.begin(), utf8.end()};
}
std::string extension(const std::filesystem::path &path) {
    auto text = path.extension().u8string();
    std::string result{text.begin(), text.end()};
    std::transform(result.begin(), result.end(), result.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return result;
}
std::vector<unsigned char> read_bytes(const std::filesystem::path &path, const std::string &where) {
    std::ifstream input(path, std::ios::binary);
    if (!input) fail(where, "cannot open image");
    input.seekg(0, std::ios::end);
    const auto size = input.tellg();
    if (size < 0 || static_cast<std::uint64_t>(size) > (256ull << 20u)) fail(where, "image exceeds 256 MiB");
    input.seekg(0, std::ios::beg);
    std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
    if (size > 0 && !input.read(reinterpret_cast<char *>(bytes.data()), size)) fail(where, "truncated image");
    char extra;
    if (input.get(extra)) fail(where, "unexpected data after image");
    return bytes;
}
float srgb_to_linear(float value) {
    return value <= .04045f ? value / 12.92f : std::pow((value + .055f) / 1.055f, 2.4f);
}
void require_reflectance(const ImageRgb &image, const std::string &where) {
    if (!image.width || !image.height || image.pixels.size() != std::uint64_t(image.width) * image.height)
        fail(where, "invalid image dimensions");
    for (const auto &pixel : image.pixels)
        if (!finite(pixel) || pixel.x < 0.f || pixel.y < 0.f || pixel.z < 0.f ||
            pixel.x > 1.f || pixel.y > 1.f || pixel.z > 1.f)
            fail(where, "image reflectance must be in [0,1]");
}
ImageRgb load_png(const std::vector<unsigned char> &bytes, const std::string &where, bool decode_srgb) {
    int width = 0, height = 0, channels = 0;
    auto *data = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &width, &height, &channels, 3);
    if (!data) fail(where, std::string{"invalid PNG ("} + stbi_failure_reason() + ")");
    if (width <= 0 || height <= 0) {
        stbi_image_free(data);
        fail(where, "invalid PNG dimensions");
    }
    ImageRgb image{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), {}};
    image.pixels.resize(image.width * static_cast<std::size_t>(image.height));
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        auto decode = [&](unsigned char value) { return decode_srgb ? srgb_to_linear(value / 255.f) : value / 255.f; };
        image.pixels[i] = {decode(data[3 * i]), decode(data[3 * i + 1]), decode(data[3 * i + 2])};
    }
    stbi_image_free(data);
    return image;
}
ImageRgb load_exr(const std::vector<unsigned char> &bytes, const std::string &where) {
    float *rgba = nullptr;
    int width = 0, height = 0;
    const char *error = nullptr;
    const auto status = LoadEXRFromMemory(&rgba, &width, &height, bytes.data(), bytes.size(), &error);
    if (status != TINYEXR_SUCCESS) {
        const std::string message = error ? error : "invalid EXR";
        if (error) FreeEXRErrorMessage(error);
        fail(where, message);
    }
    ImageRgb image{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), {}};
    image.pixels.resize(image.width * static_cast<std::size_t>(image.height));
    for (std::size_t i = 0; i < image.pixels.size(); ++i)
        image.pixels[i] = {rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]};
    free(rgba);
    return image;
}
} // namespace

ImageRgb load_reflectance_image(const std::filesystem::path &path, bool decode_srgb) {
    const auto where = location(path);
    const auto ext = extension(path);
    ImageRgb image;
    if (ext == ".pfm") image = load_pfm(path);
    else if (ext == ".png") image = load_png(read_bytes(path, where), where, decode_srgb);
    else if (ext == ".exr") image = load_exr(read_bytes(path, where), where);
    else fail(where, "only PFM, PNG and EXR reflectance images are supported");
    require_reflectance(image, where);
    return image;
}

} // namespace sowilo
