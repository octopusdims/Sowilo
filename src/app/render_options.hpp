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
    std::uint32_t cpu_threads{};     // Zero selects hardware concurrency.
    std::filesystem::path cpu_cache; // Empty disables persistent native object caching.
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
inline constexpr std::uint32_t cli_mnee = 1u << 5;
inline constexpr std::uint32_t cli_transmittance = 1u << 6;
inline constexpr std::uint32_t cli_ray_steps = 1u << 7;
inline constexpr std::uint32_t cli_series_order = 1u << 8;
inline constexpr std::uint32_t cli_volume_sampling = 1u << 9;
inline constexpr std::uint32_t cli_volume_direct = 1u << 10;
inline constexpr std::uint32_t cli_volume_guide = 1u << 11;
inline constexpr std::uint32_t cli_volume_statistics = 1u << 12;
inline constexpr std::uint32_t cli_guide_rate = 1u << 13;
inline constexpr std::uint32_t cli_functional_guide = 1u << 14;
inline constexpr std::uint32_t cli_quadrature = 1u << 15;
inline constexpr std::uint32_t cli_volume_control = 1u << 16;
inline constexpr std::uint32_t cli_volume_control_resolution = 1u << 17;
inline constexpr std::uint32_t cli_volume_control_grid = 1u << 18;
inline constexpr std::uint32_t cli_exposure = 1u << 19;
inline constexpr std::uint32_t cli_tone = 1u << 20;
inline constexpr std::uint32_t cli_aov = 1u << 21;
inline constexpr std::uint32_t cli_film = 1u << 22;
inline constexpr std::uint32_t cli_path = 1u << 23;
inline constexpr std::uint32_t cli_out = 1u << 24;
inline constexpr std::uint32_t cli_manifold_method = 1u << 26;
inline constexpr std::uint32_t cli_sms_trial_batch = 1u << 27;
inline constexpr std::uint32_t cli_manifold_statistics = 1u << 28;
inline constexpr std::uint32_t cli_manifold_seed_points = 1u << 25;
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
