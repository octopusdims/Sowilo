#pragma once
#include "app/render_options.hpp"
#include "app/output_plan.hpp"
#include <chrono>

namespace runes {
class Context;
} // namespace runes

namespace sowilo {
[[nodiscard]] int run_render(const runes::Context &, RenderOptions, const OutputPlan &,
                             std::chrono::steady_clock::time_point start, double validation_ms);
} // namespace sowilo
