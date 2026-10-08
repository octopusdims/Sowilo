#pragma once
#include "core/render_settings.hpp"
#include "film/tone_settings.hpp"
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sowilo {
enum class FilmFormat { Ppm, Pfm, Exr, Png };
// The renderer settings are the base, so their names, defaults and validation
// stay in one struct. Scene, output and display fields belong to the application.
struct RenderOptions : RenderSettings {
    std::filesystem::path scene;
    std::optional<std::filesystem::path> output_name, output_directory, log;
    std::string backend{"auto"};
    std::uint32_t width{256}, height{256}, spp{64};
    FilmFormat film{FilmFormat::Ppm};
    ToneSettings tone;
    bool preview{}, show_timing{}, size_set{};
};
[[nodiscard]] inline std::string_view film_name(FilmFormat format) {
    switch (format) {
    case FilmFormat::Ppm:
        return "ppm";
    case FilmFormat::Pfm:
        return "pfm";
    case FilmFormat::Exr:
        return "exr";
    case FilmFormat::Png:
        return "png";
    }
    throw std::invalid_argument("invalid film format");
}
} // namespace sowilo
