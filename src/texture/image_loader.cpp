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
#include <memory>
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
void require_reflectance(const ImageRgb &image, const std::string &where) {
    if (!image.width || !image.height || image.pixels.size() != std::uint64_t(image.width) * image.height)
        fail(where, "invalid image dimensions");
    for (const auto &pixel : image.pixels)
        if (!finite(pixel) || pixel.x < 0.f || pixel.y < 0.f || pixel.z < 0.f ||
            pixel.x > 1.f || pixel.y > 1.f || pixel.z > 1.f)
            fail(where, "image reflectance must be in [0,1]");
}
void require_coverage(const std::vector<float> &alpha, const ImageRgb &image, const std::string &where) {
    if (alpha.empty()) return;
    if (alpha.size() != image.pixels.size()) fail(where, "alpha plane dimensions do not match the image");
    for (const auto value : alpha)
        if (!std::isfinite(value) || value < 0.f || value > 1.f)
            fail(where, "image alpha must be in [0,1]");
}
struct PngPixels {
    int width{}, height{}, channels{};
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> data{nullptr, stbi_image_free};
};
PngPixels read_png(const std::vector<unsigned char> &bytes, const std::string &where) {
    PngPixels result;
    result.data.reset(stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()),
        &result.width, &result.height, &result.channels, 4));
    if (!result.data) fail(where, std::string{"invalid PNG ("} + stbi_failure_reason() + ")");
    if (result.width <= 0 || result.height <= 0) fail(where, "invalid PNG dimensions");
    return result;
}
DecodedImage load_png(const std::vector<unsigned char> &bytes, const std::string &where, bool decode_srgb) {
    const auto png = read_png(bytes, where);
    const auto *data = png.data.get();
    DecodedImage result{ImageRgb{static_cast<std::uint32_t>(png.width), static_cast<std::uint32_t>(png.height), {}}, {}};
    result.image.pixels.resize(result.image.width * static_cast<std::size_t>(result.image.height));
    const bool has_alpha = png.channels == 2 || png.channels == 4;
    if (has_alpha) result.alpha.resize(result.image.pixels.size());
    for (std::size_t i = 0; i < result.image.pixels.size(); ++i) {
        auto decode = [&](unsigned char value) { return decode_byte(value, decode_srgb); };
        result.image.pixels[i] = {decode(data[4 * i]), decode(data[4 * i + 1]), decode(data[4 * i + 2])};
        if (has_alpha) result.alpha[i] = data[4 * i + 3] / 255.f;
    }
    require_coverage(result.alpha, result.image, where);
    return result;
}
// tinyexr always reports RGBA; without probing the header, a source with no A
// channel would surface a fabricated opaque alpha plane.
bool exr_has_alpha(const std::vector<unsigned char> &bytes, const std::string &where) {
    const char *error = nullptr;
    EXRVersion version;
    if (ParseEXRVersionFromMemory(&version, bytes.data(), bytes.size()) != TINYEXR_SUCCESS)
        fail(where, "invalid EXR");
    EXRHeader header;
    InitEXRHeader(&header);
    const int status = ParseEXRHeaderFromMemory(&header, &version, bytes.data(), bytes.size(), &error);
    if (status != TINYEXR_SUCCESS) {
        const std::string message = error ? error : "invalid EXR";
        if (error) FreeEXRErrorMessage(error);
        FreeEXRHeader(&header);
        fail(where, message);
    }
    bool found = false;
    for (int i = 0; i < header.num_channels; ++i)
        if (std::string{header.channels[i].name} == "A") found = true;
    FreeEXRHeader(&header);
    return found;
}
DecodedImage load_exr(const std::vector<unsigned char> &bytes, const std::string &where) {
    const bool has_alpha = exr_has_alpha(bytes, where);
    float *rgba = nullptr;
    int width = 0, height = 0;
    const char *error = nullptr;
    const auto status = LoadEXRFromMemory(&rgba, &width, &height, bytes.data(), bytes.size(), &error);
    if (status != TINYEXR_SUCCESS) {
        const std::string message = error ? error : "invalid EXR";
        if (error) FreeEXRErrorMessage(error);
        fail(where, message);
    }
    const std::unique_ptr<float, decltype(&free)> pixels{rgba, free};
    if (width <= 0 || height <= 0) fail(where, "invalid EXR dimensions");
    DecodedImage result{ImageRgb{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), {}}, {}};
    result.image.pixels.resize(result.image.width * static_cast<std::size_t>(result.image.height));
    if (has_alpha) result.alpha.resize(result.image.pixels.size());
    for (std::size_t i = 0; i < result.image.pixels.size(); ++i) {
        result.image.pixels[i] = {rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]};
        if (has_alpha) result.alpha[i] = rgba[4 * i + 3];
    }
    return result;
}
} // namespace

DecodedImage load_reflectance_image(const std::filesystem::path &path, bool decode_srgb) {
    const auto where = location(path);
    const auto ext = extension(path);
    DecodedImage result;
    if (ext == ".pfm") result.image = load_pfm(path);
    else if (ext == ".png") result = load_png(read_bytes(path, where), where, decode_srgb);
    else if (ext == ".exr") result = load_exr(read_bytes(path, where), where);
    else fail(where, "only PFM, PNG and EXR reflectance images are supported");
    require_reflectance(result.image, where);
    require_coverage(result.alpha, result.image, where);
    return result;
}

ImageRgb load_radiance_image(const std::filesystem::path &path) {
    const auto where = location(path), ext = extension(path);
    ImageRgb image;
    if (ext == ".pfm") image = load_pfm(path);
    else if (ext == ".exr") image = load_exr(read_bytes(path,where),where).image;
    else fail(where,"only PFM and EXR radiance images are supported");
    for (const auto pixel : image.pixels)
        if (!finite(pixel) || pixel.x < 0.f || pixel.y < 0.f || pixel.z < 0.f)
            fail(where,"environment radiance must be finite and nonnegative");
    return image;
}

ImageTexture load_texture_image(const std::filesystem::path &path, bool decode_srgb) {
    ImageTexture result;
    if (extension(path) == ".png") {
        const auto png = read_png(read_bytes(path, location(path)), location(path));
        result.image.width = static_cast<std::uint32_t>(png.width);
        result.image.height = static_cast<std::uint32_t>(png.height);
        result.rgba8.resize(std::size_t(png.width) * png.height);
        result.srgb = decode_srgb;
        result.packed_alpha = png.channels == 2 || png.channels == 4;
        for (std::size_t i = 0; i < result.rgba8.size(); ++i) {
            const auto *p = png.data.get() + 4 * i;
            result.rgba8[i] = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8u) |
                (std::uint32_t(p[2]) << 16u) | (std::uint32_t(p[3]) << 24u);
        }
    } else {
        auto decoded = load_reflectance_image(path, decode_srgb);
        result.image = std::move(decoded.image); result.alpha = std::move(decoded.alpha);
    }
    return result;
}

} // namespace sowilo
