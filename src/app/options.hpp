#pragma once
#include "app/render_options.hpp"
#include <span>
#include <string>
#include <string_view>

namespace sowilo {
enum class Command { Render, Help, HelpAll, Version, Validate, DeviceInfo };
struct CliOptions {
    Command command{Command::Render};
    RenderOptions render;
};
[[nodiscard]] CliOptions parse_cli(std::span<const std::string_view>);
[[nodiscard]] RenderOptions parse_render_options(std::span<const std::string_view>);
[[nodiscard]] std::string render_usage(bool all = false);
} // namespace sowilo
