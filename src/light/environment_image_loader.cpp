#include "light/environment_image_loader.hpp"

#include <bit>
#include <fstream>
#include <locale>
#include <sstream>

namespace sowilo {
namespace {
[[noreturn]] void fail(const std::string &where, const std::string &message) {
    throw SceneError(where + ": " + message);
}
std::string location(const std::filesystem::path &path) {
    const auto utf8 = path.generic_u8string();
    return {utf8.begin(), utf8.end()};
}
std::string trim(std::string line) {
    if (const auto comment = line.find('#'); comment != std::string::npos) line.resize(comment);
    const auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return line.substr(first, line.find_last_not_of(" \t\r\n") - first + 1);
}
void no_extra(std::istringstream &stream, const std::string &where) {
    std::string extra;
    if (stream >> extra) fail(where, "unexpected extra data");
}
} // namespace

ImageRgb load_pfm(const std::filesystem::path &path) {
    const auto where = location(path);
    std::ifstream input(path, std::ios::binary);
    if (!input) fail(where, "cannot open PFM");
    auto header_line = [&] {
        std::string line;
        while (std::getline(input, line)) {
            line = trim(std::move(line));
            if (!line.empty()) return line;
        }
        fail(where, "truncated PFM header");
    };
    if (header_line() != "PF") fail(where, "only RGB PFM (PF) is supported");
    std::uint64_t width{}, height{};
    std::istringstream extent(header_line());
    extent.imbue(std::locale::classic());
    if (!(extent >> width >> height) || width == 0 || height == 0 || width > 65536 || height > 65536)
        fail(where, "invalid PFM dimensions");
    no_extra(extent, where);
    const std::uint64_t count = width * height;
    if (count > (256ull << 20u) / (3 * sizeof(float))) fail(where, "PFM exceeds 256 MiB pixel limit");
    float scale{};
    std::istringstream scale_stream(header_line());
    scale_stream.imbue(std::locale::classic());
    if (!(scale_stream >> scale) || !std::isfinite(scale) || scale == 0.f) fail(where, "invalid PFM scale");
    no_extra(scale_stream, where);
    std::vector<std::uint32_t> data(static_cast<std::size_t>(count) * 3);
    const auto bytes = static_cast<std::streamsize>(data.size() * sizeof(std::uint32_t));
    if (!input.read(reinterpret_cast<char *>(data.data()), bytes)) fail(where, "truncated PFM pixels");
    char extra;
    if (input.get(extra)) fail(where, "unexpected data after PFM pixels");
    const bool swap = (scale < 0.f) != (std::endian::native == std::endian::little);
    ImageRgb result{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), {}};
    result.pixels.resize(static_cast<std::size_t>(count));
    for (std::uint32_t y = 0; y < result.height; ++y) {
        for (std::uint32_t x = 0; x < result.width; ++x) {
            const auto source = (static_cast<std::size_t>(result.height - y - 1) * result.width + x) * 3;
            auto component = [&](unsigned c) {
                std::uint32_t bits = data[source + c];
                if (swap)
                    bits = ((bits & 0xffu) << 24u) | ((bits & 0xff00u) << 8u) | ((bits >> 8u) & 0xff00u) |
                           ((bits >> 24u) & 0xffu);
                const float value = std::bit_cast<float>(bits) * std::abs(scale);
                if (!std::isfinite(value) || value < 0.f) fail(where, "PFM radiance must be finite and nonnegative");
                return value;
            };
            result.pixels[static_cast<std::size_t>(y) * result.width + x] = {component(0), component(1), component(2)};
        }
    }
    return result;
}

} // namespace sowilo
