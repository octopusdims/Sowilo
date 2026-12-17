#include "app/options.hpp"
#include "app/film_output.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool pass, const char *message) {
    if (!pass) throw std::runtime_error(message);
}
sowilo::RenderOptions parse(std::initializer_list<std::string_view> args) {
    return sowilo::parse_render_options(std::span(args.begin(), args.size()));
}
void rejects(std::initializer_list<std::string_view> args) {
    bool caught = false;
    try {
        (void)parse(args);
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    check(caught, "invalid render options accepted");
}
} // namespace
int main() {
    try {
        const auto defaults = parse({"scenes/cornell_box/scene.json"});
        check(defaults.width == 256 && defaults.height == 256 && defaults.spp == 64 && defaults.depth == 4 &&
                  !defaults.size_set,
              "defaults");
        check(defaults.backend == "auto", "backend defaults to automatic selection");
        check(defaults.integrator == sowilo::IntegratorKind::Path && !defaults.initial_radius &&
                  !defaults.photons_per_iteration && defaults.sppm_alpha == 2.f / 3.f,
              "path and SPPM defaults");
        const auto sppm = parse({"a.json", "--integrator", "sppm", "--initial-radius", "0.125",
                                 "--photons-per-iteration", "1097", "--sppm-alpha", "0.5"});
        check(sppm.integrator == sowilo::IntegratorKind::Sppm && sppm.initial_radius == .125f &&
                  sppm.photons_per_iteration == 1097 && sppm.sppm_alpha == .5f,
              "SPPM parameters");
        const std::array<std::string_view, 6> validate_sppm{"--validate", "a.json",           "--integrator",
                                                            "sppm",       "--initial-radius", "0.25"};
        check(sowilo::parse_cli(validate_sppm).render.initial_radius == .25f, "validate accepts SPPM overrides");
        rejects({"a.json", "--integrator", "ppm"});
        rejects({"a.json", "--photons-per-iteration", "0"});
        rejects({"a.json", "--photons-per-iteration", "4294967296"});
        rejects({"a.json", "--initial-radius", "0"});
        rejects({"a.json", "--initial-radius", "nan"});
        rejects({"a.json", "--initial-radius", "inf"});
        rejects({"a.json", "--sppm-alpha", "-1"});
        rejects({"a.json", "--sppm-alpha", "1"});
        rejects({"a.json", "--sppm-alpha", "0.1f"});
        check(defaults.color_mode == sowilo::ColorMode::Rgb && !(defaults.specified & sowilo::cli_color_mode),
              "color mode defaults to RGB without a CLI override");
        check(parse({"a.json", "--color-mode", "spectral"}).color_mode == sowilo::ColorMode::Spectral,
              "explicit spectral mode");
        check(parse({"--color-mode", "spectral", "a.json", "--color-mode", "rgb"}).color_mode == sowilo::ColorMode::Rgb,
              "repeated color mode uses the last value");
        const std::array<std::string_view, 4> validate_args{"--validate", "a.json", "--color-mode", "spectral"};
        const auto validation = sowilo::parse_cli(validate_args);
        check(validation.command == sowilo::Command::Validate &&
                  validation.render.color_mode == sowilo::ColorMode::Spectral &&
                  (validation.render.specified & sowilo::cli_color_mode),
              "validate accepts a color mode override");
        rejects({"a.json", "--color-mode", "xyz"});
        rejects({"a.json", "--color-mode"});
        check(defaults.tone.mapping == sowilo::ToneMapping::Standard && defaults.tone.exposure_ev == 0.f,
              "display defaults to Standard at zero exposure");
        check(parse({"a.json", "--backend", "metal", "--backend", "auto"}).backend == "auto",
              "explicit automatic backend");
        check(parse({"a.json", "--backend", "metal"}).backend == "metal", "explicit Metal backend");
        check(parse({"a.json", "--backend", "vulkan"}).backend == "vulkan", "explicit Vulkan backend");
        const auto cpu = parse({"a.json", "--backend", "cpu", "--cpu-threads", "3"});
        check(cpu.backend == "cpu" && cpu.cpu_threads == 3, "CPU backend and worker thread count");
        check(parse({"a.json", "--backend", "cpu", "--cpu-threads", "0"}).cpu_threads == 0,
              "CPU options accept automatic thread count");
        rejects({"a.json", "--cpu-threads", "-1"});
        rejects({"a.json", "--cpu-threads", "4294967296"});
        rejects({"a.json", "--cpu-cache", "cache/native"});
        rejects({"a.json", "--ir-optimization", "on"});
        rejects({"a.json", "--ir-optimization", "off"});
        for (const bool all : {false, true}) {
            const auto usage = sowilo::render_usage(all);
            check(usage.find("--cpu-cache") == std::string::npos &&
                      usage.find("--ir-optimization") == std::string::npos,
                  "help exposes experimental compiler options");
        }
        check(sowilo::render_usage(true).find("--cpu-threads") != std::string::npos,
              "CPU worker thread option is missing from advanced help");
        check(sowilo::plan_render_output(defaults, {}, "render.log").beauty ==
                  std::filesystem::path("out/scene/scene.ppm"),
              "default output directory");
        const auto custom = parse({"a.json", "--backend", "vulkan",    "--size", "1280",       "720",        "--spp",
                                   "24",     "--depth",   "12",        "--seed", "4294967295", "--exposure", "-1.5",
                                   "--tone", "reinhard",  "--preview", "--path", "test",       "--out",      "result"});
        check(custom.width == 1280 && custom.height == 720 && custom.size_set && custom.spp == 24 &&
                  custom.depth == 12 && custom.seed == 0xffffffffu && custom.tone.exposure_ev == -1.5f &&
                  custom.tone.mapping == sowilo::ToneMapping::Reinhard && custom.preview,
              "explicit render options");
        check(parse({"--tone", "reinhard", "a.json", "--tone", "standard"}).tone.mapping ==
                  sowilo::ToneMapping::Standard,
              "repeated view options use the last value");
        check(parse({"a.json", "--exposure", "-1", "--exposure", "2"}).tone.exposure_ev == 2.f,
              "repeated exposure options use the last value");
        for (const auto all : {false, true}) {
            check(sowilo::render_usage(all).find("--batch-spp") == std::string::npos, "removed option in help");
            check(sowilo::render_usage(all).find("--tone") != std::string::npos,
                  "view option must appear in common help");
        }
        const auto detailed = sowilo::render_usage(true);
        auto separated = [&](std::string_view label, std::string_view description) {
            const auto pos = detailed.find(label);
            check(pos != std::string::npos, "help option is listed");
            const auto after = pos + label.size();
            check(after + 1 < detailed.size() && detailed[after] == ' ' && detailed[after + 1] == ' ' &&
                      detailed.find(description, after) != std::string::npos,
                  "long help labels stay separated from their descriptions");
        };
        separated("--volume-statistics", "Record volume coefficient");
        for (const auto flag : {"--batch-spp", "--batch-spp=8"}) {
            bool migration = false;
            try {
                (void)parse({"a.json", flag, "8"});
            } catch (const std::invalid_argument &e) {
                migration = std::string_view(e.what()).find("delete it") != std::string_view::npos;
            }
            check(migration, "removed batch option needs migration instructions");
        }
        rejects({});
        rejects({"--preview"});
        rejects({"a.json", "--unknown"});
        rejects({"a.json", "--spp"});
        rejects({"a.json", "--spp", "0"});
        rejects({"a.json", "--spp", "-1"});
        rejects({"a.json", "--spp", "1.5"});
        rejects({"a.json", "--size", "1"});
        rejects({"a.json", "--size", "4294967295", "2"});
        check(parse({"a.json", "--seed", "18446744073709551615"}).seed == ~std::uint64_t{0}, "64-bit seed");
        rejects({"a.json", "--seed", "18446744073709551616"});
        rejects({"a.json", "--depth", "1025"});
        rejects({"a.json", "--exposure", "nan"});
        rejects({"a.json", "--exposure", "inf"});
        rejects({"a.json", "--exposure", "1024"});
        rejects({"a.json", "--exposure", "-1075"});
        rejects({"a.json", "--tone"});
        rejects({"a.json", "--tone", "--preview"});
        rejects({"a.json", "--tone", "agx"});
        rejects({"a.json", "--tone", ""});
        rejects({"--version", "--tone", "standard"});
        check(parse({"--spp", "1", "a.json", "--spp", "2", "--depth", "0", "--time", "--preview", "--preview"}).spp ==
                  2,
              "repeated options");
        check(parse({"--", "--scene.json"}).scene == "--scene.json", "option terminator");
        rejects({"a.json", "--backend", "cuda"});
        rejects({"a.json", "--out", "test/result"});
        rejects({"a.json", "--out", ""});
        rejects({"a.json", "--batch-spp", "0"});
        rejects({"a.json", "--log", "--time"});
        rejects({"a.json", "--film", "bmp"});
        auto output = [](std::initializer_list<std::string_view> args) {
            return sowilo::plan_render_output(parse(args), {}, "render.log");
        };
        check(output({"scene.json", "--out", "test"}).beauty == "out/test/test.ppm", "named directory");
        check(output({"scene.json", "--path", "results/demo/"}).beauty == "results/demo/demo.ppm", "directory name");
        check(output({"scene.json", "--path", "results/unused/../demo", "--out", "test", "--film", "exr"}).beauty ==
                  "results/demo/test.exr",
              "explicit name and normalization");
        check(output({"scenes/scene.json", "--path", "."}).beauty == "./scene.ppm", "dot directory");
        check(output({"scene.json", "--out", "test.exr", "--film", "exr"}).beauty == "out/test.exr/test.exr.exr",
              "extension is appended");
        bool conflict = false;
        try {
            (void)output({"scene.json", "--path", ".", "--log", "./scene.json"});
        } catch (const std::invalid_argument &) {
            conflict = true;
        }
        check(conflict, "scene collision");
        check(parse({"a.json", "--aov", "ns,ng", "--aov", "shadow,ns,ns-raw"}).aovs == 15, "AOV repeats merge");
        rejects({"a.json", "--validate-numerics"});
        const auto diagnostics =
            output({"scene.json", "--path", "results/demo", "--film", "exr", "--aov", "ng,shadow"});
        check(diagnostics.aovs.size() == 2 && diagnostics.aovs[0].path == "results/demo/demo_shadow.exr" &&
                  diagnostics.aovs[1].path == "results/demo/demo_ng.exr",
              "AOV output paths");
        rejects({"a.json", "--aov", "ng,"});
        rejects({"a.json", "--aov", "normal"});
        rejects({"a.json", "--sampler", "bad"});
        rejects({"a.json", "--light-sampler", "bad"});
        check(defaults.transmittance == sowilo::TransmittanceKind::ResidualRatio, "default residual tracking");
        check(parse({"a.json", "--transmittance", "rt"}).transmittance == sowilo::TransmittanceKind::Ratio,
              "ratio tracking option");
        check(parse({"a.json", "--transmittance", "dt"}).transmittance == sowilo::TransmittanceKind::Delta,
              "delta tracking option");
        check(parse({"a.json", "--transmittance", "rrt"}).transmittance == sowilo::TransmittanceKind::ResidualRatio,
              "residual ratio tracking option");
        const auto manifold = parse({"a.json", "--mnee", "--mnee-statistics", "--mnee-trial-batch", "7"});
        check(manifold.mnee && manifold.mnee_statistics && manifold.mnee_trial_batch == 7, "MNEE options");
        check(!(manifold.specified & sowilo::cli_integrator), "MNEE must not select an integrator");
        check(!(parse({"a.json", "--integrator", "path"}).specified & sowilo::cli_mnee),
              "an explicit path selection must keep the scene MNEE setting");
        check(!parse({"a.json", "--no-mnee"}).mnee && !parse({"a.json"}).mnee, "MNEE opt-in");
        check(parse({"a.json", "--volume-statistics"}).volume_statistics, "volume statistics option");
        for (const auto option : {"--volume-sampling", "--volume-direct-sampling", "--volume-direction-guide",
                                  "--volume-control", "--volume-control-grid"})
            rejects({"a.json", option, "collision"});
        for (const auto value : {"rdt", "rm-midpoint", "rm-jittered", "ps-single", "ps-truncated", "ps-recursive",
                                 "ps-cmf", "ps-cmf-majorant", "urm", "urm-biased", "bad"})
            rejects({"a.json", "--transmittance", value});
        for (const auto value : {"functional", "bad"}) rejects({"a.json", "--volume-sampling", value});
        for (const auto value : {"auto", "distance", "equiangular", "mis"})
            rejects({"a.json", "--volume-direct-sampling", value});
        rejects({"a.json", "--volume-direction-guide", "lighting-cache"});
        rejects({"a.json", "--volume-control", "trilinear-continuous"});
        rejects({"a.json", "--volume-control", "trilinear-discontinuous"});
        rejects({"a.json", "--volume-control-grid", "voxel8"});
        rejects({"a.json", "--manifold-statistics"});
        rejects({"a.json", "--mnee-trial-batch", "0"});
        rejects({"a.json", "--mnee-trial-batch", "-1"});
        for (const auto option :
             {"--ray-steps", "--series-order", "--series-terms", "--series-probability", "--series-tau",
              "--urm-capacity", "--volume-guide", "--volume-guide-rate", "--volume-quadrature",
              "--volume-control-resolution", "--manifold-seed-points", "--manifold-method", "--sms-trial-batch"})
            rejects({"a.json", option, "0"});
        rejects({"a.json", "--volume-sampling"});
        std::cout << "render option tests passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
