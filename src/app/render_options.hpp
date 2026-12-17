#pragma once
#include "scene/render_settings.hpp"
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
    std::uint32_t cpu_threads{};     // Zero selects hardware concurrency.
    std::uint32_t width{256}, height{256}, spp{64};
    FilmFormat film{FilmFormat::Ppm};
    ToneSettings tone;
    bool preview{}, show_timing{}, size_set{};
    // Bits record flags present on the command line. Unset fields keep the scene value.
    std::uint32_t specified{};
};
inline constexpr std::uint32_t cli_spp = 1u << 0;
inline constexpr std::uint32_t cli_depth = 1u << 1;
inline constexpr std::uint32_t cli_seed = 1u << 2;
inline constexpr std::uint32_t cli_sampler = 1u << 3;
inline constexpr std::uint32_t cli_light_sampler = 1u << 4;
inline constexpr std::uint32_t cli_transmittance = 1u << 5;
inline constexpr std::uint32_t cli_volume_statistics = 1u << 6;
inline constexpr std::uint32_t cli_exposure = 1u << 7;
inline constexpr std::uint32_t cli_tone = 1u << 8;
inline constexpr std::uint32_t cli_aov = 1u << 9;
inline constexpr std::uint32_t cli_film = 1u << 10;
inline constexpr std::uint32_t cli_path = 1u << 11;
inline constexpr std::uint32_t cli_out = 1u << 12;
inline constexpr std::uint32_t cli_color_mode = 1u << 13;
inline constexpr std::uint32_t cli_integrator = 1u << 14;
inline constexpr std::uint32_t cli_photons = 1u << 15;
inline constexpr std::uint32_t cli_initial_radius = 1u << 16;
inline constexpr std::uint32_t cli_sppm_alpha = 1u << 17;
inline constexpr std::uint32_t cli_sppm_settings = cli_photons | cli_initial_radius | cli_sppm_alpha;
inline constexpr std::uint32_t cli_mnee = 1u << 18;
inline constexpr std::uint32_t cli_mnee_controls = 1u << 19;
inline constexpr ColorMode effective_color_mode(const RenderOptions &options, const RenderSettings &scene) {
    return options.specified & cli_color_mode ? options.color_mode : scene.color_mode;
}
inline constexpr std::array film_format_choices{Choice{"ppm", FilmFormat::Ppm}, Choice{"pfm", FilmFormat::Pfm},
                                                Choice{"exr", FilmFormat::Exr}, Choice{"png", FilmFormat::Png}};
[[nodiscard]] inline std::string_view film_name(FilmFormat format) {
    const auto name = choice_name(format, film_format_choices, std::string_view{});
    if (name.empty()) throw std::invalid_argument("invalid film format");
    return name;
}
[[nodiscard]] inline std::optional<FilmFormat> film_format_from_name(std::string_view name) {
    return choice_from_name(name, film_format_choices);
}
} // namespace sowilo
