#include "scene/scene.hpp"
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
        options.log = unicode.beauty;
        const auto unicode_bytes = unicode.beauty.generic_u8string();
        rejects(options, std::string{unicode_bytes.begin(), unicode_bytes.end()});
        options.log = "render.log";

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
        scene.settings.color_mode = sowilo::ColorMode::Spectral;
        sowilo::adopt_scene_render(from_scene, scene);
        check(from_scene.color_mode == sowilo::ColorMode::Spectral, "scene sets color mode without a CLI override");
        auto rgb_override = from_scene;
        rgb_override.color_mode = sowilo::ColorMode::Rgb;
        rgb_override.specified |= sowilo::cli_color_mode;
        sowilo::adopt_scene_render(rgb_override, scene);
        check(rgb_override.color_mode == sowilo::ColorMode::Rgb, "explicit RGB overrides scene spectral mode");
        sowilo::HostScene sppm_scene;
        sppm_scene.settings.integrator = sowilo::IntegratorKind::Sppm;
        sppm_scene.settings.initial_radius = .125f;
        sppm_scene.settings.photons_per_iteration = 4096;
        sppm_scene.settings.sppm_alpha = .5f;
        sowilo::RenderOptions sppm;
        sppm.specified = sowilo::cli_photons;
        sppm.photons_per_iteration = 17;
        sowilo::adopt_scene_render(sppm, sppm_scene);
        check(sppm.integrator == sowilo::IntegratorKind::Sppm && sppm.initial_radius == .125f &&
                  sppm.photons_per_iteration == 17 && sppm.sppm_alpha == .5f,
              "SPPM scene parameters and CLI overrides");
        sowilo::RenderOptions path_override;
        path_override.specified = sowilo::cli_integrator;
        sowilo::adopt_scene_render(path_override, sppm_scene);
        check(path_override.integrator == sowilo::IntegratorKind::Path && !path_override.photons_per_iteration,
              "path override leaves SPPM scene parameters inactive");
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
        std::cout << "output plan tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
