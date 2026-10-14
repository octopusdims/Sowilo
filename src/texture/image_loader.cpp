#include "texture/image_loader.hpp"
#include "core/path.hpp"
#include "texture/pfm_loader.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>
#include <tinyexr.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace sowilo {
namespace {
// Owns only headers populated by the decoder, including partial parse results.
struct DecodedExrHeader {
    EXRHeader value;
    DecodedExrHeader() { InitEXRHeader(&value); }
    ~DecodedExrHeader() { FreeEXRHeader(&value); }
    DecodedExrHeader(const DecodedExrHeader &) = delete;
    DecodedExrHeader &operator=(const DecodedExrHeader &) = delete;
    DecodedExrHeader(DecodedExrHeader &&) = delete;
    DecodedExrHeader &operator=(DecodedExrHeader &&) = delete;
};

struct DecodedImage {
    ImageRgb image;
    std::vector<float> alpha; // Empty when the source has no alpha channel.
};

[[noreturn]] void fail(const std::string &where, const std::string &message) {
    throw SceneError(where + ": " + message);
}
std::string extension(const std::filesystem::path &path) {
    auto text = path.extension().u8string();
    return ascii_lowercase(std::string{text.begin(), text.end()});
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
struct PngPixels {
    int width{}, height{}, channels{};
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> data{nullptr, stbi_image_free};
};
PngPixels read_png(const std::vector<unsigned char> &bytes, const std::string &where) {
    PngPixels result;
    result.data.reset(stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &result.width, &result.height,
                                            &result.channels, 4));
    if (!result.data) fail(where, std::string{"invalid PNG ("} + stbi_failure_reason() + ")");
    if (result.width <= 0 || result.height <= 0) fail(where, "invalid PNG dimensions");
    return result;
}
// tinyexr always reports RGBA; without probing the header, a source with no A
// channel would surface a fabricated opaque alpha plane.
bool exr_has_alpha(const std::vector<unsigned char> &bytes, const std::string &where) {
    const char *error = nullptr;
    EXRVersion version;
    if (ParseEXRVersionFromMemory(&version, bytes.data(), bytes.size()) != TINYEXR_SUCCESS) fail(where, "invalid EXR");
    DecodedExrHeader owned_header;
    auto &header = owned_header.value;
    const int status = ParseEXRHeaderFromMemory(&header, &version, bytes.data(), bytes.size(), &error);
    const std::unique_ptr<const char, decltype(&FreeEXRErrorMessage)> error_message{error, FreeEXRErrorMessage};
    if (status != TINYEXR_SUCCESS) fail(where, error ? error : "invalid EXR");
    bool found = false;
    for (int i = 0; i < header.num_channels; ++i)
        if (std::string{header.channels[i].name} == "A") found = true;
    return found;
}
DecodedImage load_exr(const std::vector<unsigned char> &bytes, const std::string &where) {
    const bool has_alpha = exr_has_alpha(bytes, where);
    float *rgba = nullptr;
    int width = 0, height = 0;
    const char *error = nullptr;
    const auto status = LoadEXRFromMemory(&rgba, &width, &height, bytes.data(), bytes.size(), &error);
    const std::unique_ptr<const char, decltype(&FreeEXRErrorMessage)> error_message{error, FreeEXRErrorMessage};
    const std::unique_ptr<float, decltype(&std::free)> pixels{rgba, std::free};
    if (status != TINYEXR_SUCCESS) fail(where, error ? error : "invalid EXR");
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

ImageFile load_image_file(const std::filesystem::path &path, StartupMetrics *metrics) {
    const auto where = utf8_path(path);
    const auto ext = extension(path);
    ImageFile result;
    if (ext == ".png") {
        StartupTimer read{metrics, "texture_file_read"};
        const auto bytes = read_bytes(path, where);
        if (metrics) metrics->count("texture_file_bytes", bytes.size());
        read.finish();
        StartupTimer decode{metrics, "png_decode"};
        const auto png = read_png(bytes, where);
        decode.finish();
        result.width = static_cast<std::uint32_t>(png.width);
        result.height = static_cast<std::uint32_t>(png.height);
        result.source_has_alpha = png.channels == 2 || png.channels == 4;
        const auto count = std::size_t(png.width) * png.height * 4;
        result.rgba8.assign(png.data.get(), png.data.get() + count);
    } else {
        StartupTimer decode{metrics, "float_texture_read_decode"};
        DecodedImage decoded;
        if (ext == ".pfm")
            decoded.image = load_pfm(path);
        else if (ext == ".exr")
            decoded = load_exr(read_bytes(path, where), where);
        else
            fail(where, "only PFM, PNG and EXR reflectance images are supported");
        decode.finish();
        result.width = decoded.image.width;
        result.height = decoded.image.height;
        result.pixels = std::move(decoded.image.pixels);
        result.alpha = std::move(decoded.alpha);
        result.source_has_alpha = !result.alpha.empty();
    }
    return result;
}

ImageTexture adopt_reflectance_image(ImageFile file, bool srgb, StartupMetrics *metrics) {
    ImageTexture result;
    result.image.width = file.width;
    result.image.height = file.height;
    StartupTimer range{metrics, "texture_pack_and_range"};
    if (!file.rgba8.empty()) {
        if (!file.pixels.empty() || !file.alpha.empty())
            throw std::invalid_argument("image has both packed and floating-point pixels");
        result.srgb = srgb;
        result.packed_alpha = file.source_has_alpha;
        result.asset = ImageAsset::png(file.width, file.height, file.rgba8);
    } else {
        ImageRgb image{file.width, file.height, std::move(file.pixels)};
        result.asset = ImageAsset::linear(std::move(image), std::move(file.alpha));
    }
    range.finish();
    if (metrics) {
        metrics->count("decoded_images");
        metrics->count("decoded_image_pixels", result.pixel_count());
    }
    return result;
}

ImageRgb load_radiance_image(const std::filesystem::path &path) {
    const auto where = utf8_path(path), ext = extension(path);
    if (ext != ".pfm" && ext != ".exr") fail(where, "only PFM and EXR radiance images are supported");
    auto file = load_image_file(path);
    return ImageRgb{file.width, file.height, std::move(file.pixels)};
}

} // namespace sowilo
