#include "app/film_output.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

sowilo::OutputPlan planned(const sowilo::RenderOptions &options, const sowilo::HostScene &scene = {}) {
    return sowilo::plan_render_output(options, scene, "render.log");
}
void rejects(const sowilo::RenderOptions &options, std::string_view reason) {
    try {
        (void)planned(options);
    } catch (const std::invalid_argument &error) {
        check(std::string_view(error.what()).find(reason) != std::string_view::npos,
              "output plan rejected for the wrong reason");
        return;
    }
    throw std::runtime_error("invalid output plan accepted");
}
} // namespace

int main() {
    try {
        sowilo::RenderOptions options;
        options.scene = "scenes/example.json";
        const auto defaults = planned(options);
        check(defaults.beauty == "out/example/example.ppm" && defaults.record == "out/example/example.json" &&
                  defaults.log == "render.log" && defaults.aovs.empty(),
              "default output plan");

        options.output_directory = std::filesystem::path{u8"results/图像"};
        options.output_name = std::filesystem::path{u8"结果"};
        options.film = sowilo::FilmFormat::Exr;
        const auto unicode = planned(options);
        check(unicode.beauty == std::filesystem::path{u8"results/图像/结果.exr"} &&
                  unicode.record == std::filesystem::path{u8"results/图像/结果.json"},
              "native Unicode paths must survive output planning");

        options.output_directory = "results/demo";
        options.output_name = "image";
        options.aovs = 15;
        const auto plan = planned(options);
        check(plan.aovs.size() == 4 && plan.aovs[0].kind == sowilo::Aov::Shadow &&
                  plan.aovs[3].kind == sowilo::Aov::NsRaw && plan.aovs[3].path == "results/demo/image_ns-raw.exr",
              "AOV order and file names");
        for (const auto &path : {plan.beauty, plan.record, plan.aovs[0].path, plan.aovs[3].path}) {
            options.log = path;
            rejects(options, "conflicting output/log paths");
        }
        options.log = "results/demo/unused/../image.exr";
        rejects(options, "conflicting output/log paths");
        options.log = "results/demo";
        rejects(options, "conflicting output/log paths");
        options.log = "results/demo/image.exr/nested.log";
        rejects(options, "conflicting output/log paths");
        options.log = options.scene;
        rejects(options, "must not overwrite the scene");
        options.log = "render.log";
        options.scene = plan.record;
        rejects(options, "must not overwrite the scene");

        options.scene = "scenes/example.json";
        options.log = "logs/";
        rejects(options, "--log must name a file");
        options.log = "render.log";
        options.output_name = "../image";
        rejects(options, "safe output name");
        options.output_name = "image";
        options.output_directory = "";
        rejects(options, "--path requires a directory");
        sowilo::RenderOptions from_scene;
        from_scene.scene = "scenes/example.json";
        sowilo::HostScene scene;
        scene.output_file = std::filesystem::path{u8"frames/盒子.exr"};
        sowilo::adopt_scene_render(from_scene, scene);
        const auto filed = planned(from_scene, scene);
        check(filed.beauty == std::filesystem::path{u8"frames/盒子.exr"} &&
                  filed.record == std::filesystem::path{u8"frames/盒子.json"},
              "film.file is the output when --path and --out are absent");
        // CLI flags are set before scene defaults are adopted in a real invocation.
        for (const auto flags : {sowilo::cli_path, sowilo::cli_out, sowilo::cli_path | sowilo::cli_out}) {
            sowilo::RenderOptions relocated;
            relocated.scene = from_scene.scene;
            relocated.specified = flags;
            if (flags & sowilo::cli_path) relocated.output_directory = "results";
            if (flags & sowilo::cli_out) relocated.output_name = "renamed";
            sowilo::adopt_scene_render(relocated, scene);
            const auto expected = flags == sowilo::cli_path  ? "results/results.exr"
                                  : flags == sowilo::cli_out ? "out/renamed/renamed.exr"
                                                             : "results/renamed.exr";
            check(planned(relocated, scene).beauty == expected, "relocation must retain the scene film format");
            relocated.film = sowilo::FilmFormat::Png;
            relocated.specified |= sowilo::cli_film;
            sowilo::adopt_scene_render(relocated, scene);
            check(planned(relocated, scene).beauty.extension() == ".png", "--film overrides the scene format");
        }
        scene.settings.manifold_seed_points = 64u;
        scene.settings.manifold_method = sowilo::ManifoldMethod::Sms;
        scene.settings.sms_trial_batch = 7u;
        scene.settings.manifold_statistics = true;
        sowilo::RenderOptions inherited;
        sowilo::adopt_scene_render(inherited, scene);
        check(inherited.manifold_method == sowilo::ManifoldMethod::Sms && inherited.sms_trial_batch == 7u &&
                  inherited.manifold_statistics,
              "scene SMS settings adopted");
        check(inherited.manifold_seed_points == 64u, "scene manifold seed count is adopted");
        inherited.manifold_seed_points = 8u;
        inherited.specified |= sowilo::cli_manifold_seed_points;
        sowilo::adopt_scene_render(inherited, scene);
        check(inherited.manifold_seed_points == 8u, "CLI manifold seed count overrides scene");
        std::cout << "output plan tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
