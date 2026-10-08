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
// Copy scene settings into options that this invocation did not set.
void adopt_scene_render(RenderOptions &, const HostScene &);
// Resolve beauty, record, and AOVs after the scene is loaded.
// --path or --out selects the location; otherwise film.file does, then out/NAME.
[[nodiscard]] OutputPlan plan_render_output(const RenderOptions &, const HostScene &,
                                            const std::filesystem::path &default_log);
} // namespace sowilo
