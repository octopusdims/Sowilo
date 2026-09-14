#include "app/options.hpp"
#include <charconv>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace sowilo {
namespace {
std::uint32_t integer(std::string_view text, std::string_view option, bool allow_zero = false) {
    std::uint32_t value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || (!allow_zero && !value))
        throw std::invalid_argument(std::string(option) + " requires " + (allow_zero ? "a uint32 integer" : "a positive uint32 integer"));
    return value;
}
float exposure(std::string_view text) {
    float value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !std::isfinite(value))
        throw std::invalid_argument("--exposure requires a finite number of stops");
    const double scale = std::exp2(static_cast<double>(value));
    if (!std::isfinite(scale) || scale == 0.)
        throw std::invalid_argument("--exposure must produce a finite positive scale");
    return value;
}
} // namespace
RenderOptions parse_render_options(std::span<const std::string_view> args) {
    if (args.empty() || args[0].starts_with("--")) throw std::invalid_argument("specify a JSON scene first");
    RenderOptions options;
    options.scene = args[0];
    options.output = std::filesystem::path("out") / options.scene.stem();
    std::set<std::string_view> seen;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const auto option = args[i];
        if (!seen.insert(option).second) throw std::invalid_argument("duplicate option: " + std::string(option));
        const auto take = [&]() {
            if (++i >= args.size()) throw std::invalid_argument("missing value for " + std::string(option));
            return args[i];
        };
        if (option == "--backend") {
            options.backend = take();
            if (options.backend != "vulkan" && options.backend != "metal")
                throw std::invalid_argument("--backend must be vulkan or metal");
        } else if (option == "--size") {
            options.width = integer(take(), option); options.height = integer(take(), option);
        } else if (option == "--spp") options.spp = integer(take(), option);
        else if (option == "--depth") options.depth = integer(take(), option);
        else if (option == "--seed") options.seed = integer(take(), option, true);
        else if (option == "--batch-spp") options.batch_spp = integer(take(), option);
        else if (option == "--out") options.output = take();
        else if (option == "--exposure") options.exposure = exposure(take());
        else if (option == "--preview") options.preview = true;
        else throw std::invalid_argument("unknown render option: " + std::string(option));
    }
    const auto pixels = static_cast<std::uint64_t>(options.width) * options.height;
    if (pixels > std::numeric_limits<std::uint32_t>::max() || options.width > std::numeric_limits<int>::max() / 3 ||
        options.height > std::numeric_limits<int>::max())
        throw std::invalid_argument("image dimensions exceed pixel or encoder limits");
    if (options.depth > 1024) throw std::invalid_argument("--depth must not exceed 1024");
    if (options.output.empty() || options.output.filename().empty())
        throw std::invalid_argument("--out requires a file prefix");
    return options;
}
} // namespace sowilo
