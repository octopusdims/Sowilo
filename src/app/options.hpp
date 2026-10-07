#pragma once
#include "core/render_settings.hpp"
#include "film/tone_settings.hpp"
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sowilo {
enum class FilmFormat { Ppm, Pfm, Exr, Png };
enum class Command { Render, Help, HelpAll, Version, Validate, DeviceInfo };
// The renderer settings are the base, so their names, defaults and validation
// stay in one struct. Scene, output and display fields belong only to the CLI.
struct RenderOptions : RenderSettings {
    std::filesystem::path scene;
    std::optional<std::filesystem::path> output_name, output_directory, log;
    std::string backend{"auto"};
    std::uint32_t width{256}, height{256}, spp{64};
    FilmFormat film{FilmFormat::Ppm};
    ToneSettings tone;
    bool preview{}, show_timing{}, size_set{};
};
struct CliOptions {
    Command command{Command::Render};
    RenderOptions render;
};
struct AovOutput {
    Aov kind;
    std::filesystem::path path;
};
struct OutputPlan {
    std::filesystem::path beauty, record, log;
    std::vector<AovOutput> aovs;
};
[[nodiscard]] std::string_view film_name(FilmFormat);
[[nodiscard]] CliOptions parse_cli(std::span<const std::string_view>);
[[nodiscard]] RenderOptions parse_render_options(std::span<const std::string_view>);
[[nodiscard]] OutputPlan plan_outputs(const RenderOptions &, const std::filesystem::path &default_log);
[[nodiscard]] std::string render_usage(bool all = false);
} // namespace sowilo
