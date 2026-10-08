#pragma once
#include "app/render_options.hpp"
#include "scene/scene.hpp"
#include <filesystem>
#include <vector>

namespace sowilo {
struct AovOutput {
    Aov kind;
    std::filesystem::path path;
};
struct OutputPlan {
    std::filesystem::path beauty, record, log;
    std::vector<AovOutput> aovs;
};
[[nodiscard]] OutputPlan plan_outputs(const RenderOptions &, const std::filesystem::path &default_log);
void adopt_scene_render(RenderOptions &, const HostScene &);
[[nodiscard]] OutputPlan plan_scene_output(const RenderOptions &, const HostScene &, const OutputPlan &fallback);
} // namespace sowilo
