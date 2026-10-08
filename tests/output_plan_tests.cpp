#include "app/output_plan.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

void rejects(const sowilo::RenderOptions &options, std::string_view reason) {
    try {
        (void)sowilo::plan_outputs(options, "render.log");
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
        const auto defaults = sowilo::plan_outputs(options, "render.log");
        check(defaults.beauty == "out/example/example.ppm" && defaults.record == "out/example/example.json" &&
                  defaults.log == "render.log" && defaults.aovs.empty(),
              "default output plan");

        options.output_directory = std::filesystem::path{u8"results/图像"};
        options.output_name = std::filesystem::path{u8"结果"};
        options.film = sowilo::FilmFormat::Exr;
        const auto unicode = sowilo::plan_outputs(options, "render.log");
        check(unicode.beauty == std::filesystem::path{u8"results/图像/结果.exr"} &&
                  unicode.record == std::filesystem::path{u8"results/图像/结果.json"},
              "native Unicode paths must survive output planning");

        options.output_directory = "results/demo";
        options.output_name = "image";
        options.aovs = 15;
        const auto plan = sowilo::plan_outputs(options, "render.log");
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
        std::cout << "output plan tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
