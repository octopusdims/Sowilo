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
struct RenderOptions {
    std::filesystem::path scene;
    std::optional<std::filesystem::path> output_name, output_directory, log;
    std::string backend{"auto"};
    std::uint32_t width{256}, height{256}, spp{64}, depth{4};
    std::uint64_t seed{};
    SamplerKind sampler{SamplerKind::Independent};
    LightSamplerKind light_sampler{LightSamplerKind::Power};
    std::uint32_t aovs{};
    FilmFormat film{FilmFormat::Ppm};
    ToneSettings tone;
    bool preview{}, show_timing{}, size_set{}, validate_numerics{};
    TransmittanceKind transmittance{TransmittanceKind::ResidualRatio};
    VolumeSamplingKind volume_sampling{VolumeSamplingKind::Collision};
    bool volume_statistics{};
    FunctionalSamplingSettings functional;
    VolumeControlSettings volume_control;
    std::uint32_t ray_marching_steps{16};
    SeriesOrderDistribution series_order{SeriesOrderDistribution::Poisson};
    bool mnee{false};
    VolumeDirectSamplingKind volume_direct_sampling{VolumeDirectSamplingKind::Collision};
    VolumeDirectionGuideKind volume_direction_guide{VolumeDirectionGuideKind::Phase};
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
