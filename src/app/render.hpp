#pragma once
#include "app/render_options.hpp"
#include <chrono>
#include <filesystem>

namespace runes {
class Context;
} // namespace runes

namespace sowilo {
[[nodiscard]] int run_render(const runes::Context &, RenderOptions, const std::filesystem::path &default_log,
                             std::chrono::steady_clock::time_point start, double validation_ms);
} // namespace sowilo
