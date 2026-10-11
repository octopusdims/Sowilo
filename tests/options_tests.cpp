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
        check(!defaults.mnee && !sowilo::RenderSettings{}.mnee, "manifold next-event estimation is opt-in");
        const auto mnee = parse({"--mnee", "a.json", "--depth", "8"});
        check(mnee.mnee && mnee.scene == "a.json" && mnee.depth == 8, "MNEE is a standalone render switch");
        check(defaults.tone.mapping == sowilo::ToneMapping::Standard && defaults.tone.exposure_ev == 0.f,
              "display defaults to Standard at zero exposure");
        check(parse({"a.json", "--backend", "metal", "--backend", "auto"}).backend == "auto",
              "explicit automatic backend");
        check(parse({"a.json", "--backend", "metal"}).backend == "metal", "explicit Metal backend");
        check(parse({"a.json", "--backend", "vulkan"}).backend == "vulkan", "explicit Vulkan backend");
        const auto cpu = parse({"a.json", "--backend", "cpu", "--cpu-threads", "3", "--cpu-cache", "cache/native"});
        check(cpu.backend == "cpu" && cpu.cpu_threads == 3 && cpu.cpu_cache == "cache/native",
              "CPU backend and compilation options");
        check(parse({"a.json", "--backend", "cpu", "--cpu-threads", "0"}).cpu_threads == 0,
              "CPU options accept automatic thread count");
        rejects({"a.json", "--cpu-threads", "-1"});
        rejects({"a.json", "--cpu-threads", "4294967296"});
        rejects({"a.json", "--cpu-cache", ""});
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
        separated("--volume-direct-sampling NAME", "collision");
        separated("--volume-direction-guide NAME", "phase");
        separated("--volume-control-resolution N", "Super-grid");
        separated("--volume-control-grid bounds|voxel8", "Bounds-fitted");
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
        check(parse({"a.json", "--transmittance", "rdt"}).transmittance == sowilo::TransmittanceKind::ResidualDelta,
              "residual delta tracking option");
        check(parse({"a.json", "--transmittance", "rm-midpoint", "--ray-steps", "32"}).ray_marching_steps == 32,
              "ray-marching step count");
        check(parse({"a.json", "--transmittance", "ps-single", "--series-order", "geometric"}).series_order ==
                  sowilo::SeriesOrderDistribution::Geometric,
              "single-term order distribution");
        check(parse({"a.json", "--transmittance", "ps-cmf"}).transmittance == sowilo::TransmittanceKind::PowerSeriesCmf,
              "CMF series option");
        check(parse({"a.json", "--transmittance", "ps-cmf-majorant"}).transmittance ==
                  sowilo::TransmittanceKind::PowerSeriesCmfMajorant,
              "majorant-guided CMF option");
        check(parse({"a.json", "--transmittance", "ps-single", "--volume-sampling", "functional"}).transmittance ==
                  sowilo::TransmittanceKind::PowerSeriesSingle,
              "single-term functional option");
        check(parse({"a.json", "--transmittance", "urm"}).transmittance ==
                  sowilo::TransmittanceKind::UnbiasedRayMarching,
              "URM option");
        check(parse({"a.json", "--transmittance", "urm-biased"}).transmittance ==
                  sowilo::TransmittanceKind::BiasedRayMarching,
              "biased URM control option");
        rejects({"a.json", "--transmittance"});
        rejects({"a.json", "--transmittance", "bad"});
        check(defaults.volume_sampling == sowilo::VolumeSamplingKind::Collision, "default collision volume sampling");
        check(parse({"a.json", "--volume-sampling", "functional"}).volume_sampling ==
                  sowilo::VolumeSamplingKind::Functional,
              "functional integration option");
        check(parse({"a.json", "--volume-sampling", "collision"}).volume_sampling ==
                  sowilo::VolumeSamplingKind::Collision,
              "legacy collision sampling option");
        check(defaults.volume_direct_sampling == sowilo::VolumeDirectSamplingKind::Collision &&
                  sowilo::RenderSettings{}.volume_direct_sampling == sowilo::VolumeDirectSamplingKind::Collision,
              "direct-distance MIS must remain opt-in");
        check(defaults.volume_direction_guide == sowilo::VolumeDirectionGuideKind::Phase &&
                  sowilo::RenderSettings{}.volume_direction_guide == sowilo::VolumeDirectionGuideKind::Phase,
              "lighting direction proposals must remain opt-in");
        const auto automatic = parse({"a.json", "--volume-direct-sampling", "auto"});
        check(automatic.volume_direct_sampling == sowilo::VolumeDirectSamplingKind::Auto &&
                  automatic.volume_sampling == sowilo::VolumeSamplingKind::Collision &&
                  automatic.volume_direction_guide == sowilo::VolumeDirectionGuideKind::Phase &&
                  automatic.transmittance == sowilo::TransmittanceKind::ResidualRatio,
              "auto preserves continuation, phase and transmittance defaults");
        check(sowilo::volume_direct_sampling_name(automatic.volume_direct_sampling) == "auto",
              "auto requested mode metadata name");
        const auto lighting = parse({"a.json", "--volume-direction-guide", "lighting-cache"});
        check(lighting.volume_direction_guide == sowilo::VolumeDirectionGuideKind::LightingCache &&
                  lighting.volume_direct_sampling == sowilo::VolumeDirectSamplingKind::Collision &&
                  lighting.functional.guide == sowilo::FunctionalGuideKind::Rrt,
              "direction proposals do not alter distance or functional sampling");
        check(sowilo::volume_direction_guide_name(lighting.volume_direction_guide) == "lighting-cache" &&
                  sowilo::volume_direction_guide_name(defaults.volume_direction_guide) == "phase",
              "direction proposal metadata names");
        check(parse({"a.json", "--volume-direct-sampling", "auto", "--volume-direction-guide", "lighting-cache"})
                      .volume_direction_guide == sowilo::VolumeDirectionGuideKind::LightingCache,
              "auto and lighting proposals can be selected independently");
        check(parse({"a.json", "--volume-direction-guide", "lighting-cache", "--volume-direction-guide", "phase"})
                      .volume_direction_guide == sowilo::VolumeDirectionGuideKind::Phase,
              "repeated direction options use the final value");
        rejects({"a.json", "--volume-direction-guide"});
        rejects({"a.json", "--volume-direction-guide", "--preview"});
        rejects({"a.json", "--volume-direction-guide", "bad"});
        rejects({"a.json", "--volume-direction-guide", ""});
        const auto direct = parse({"a.json", "--volume-direct-sampling", "distance-equiangular-mis"});
        check(direct.volume_direct_sampling == sowilo::VolumeDirectSamplingKind::DistanceEquiangularMis &&
                  direct.volume_sampling == sowilo::VolumeSamplingKind::Collision &&
                  direct.transmittance == sowilo::TransmittanceKind::ResidualRatio,
              "direct-distance sampling preserves continuation and transmittance defaults");
        check(sowilo::volume_direct_sampling_name(direct.volume_direct_sampling) == "distance-equiangular-mis",
              "direct-distance mode metadata name");
        check(sowilo::render_usage(true).find("--volume-direct-sampling") != std::string::npos,
              "direct-distance option missing from advanced help");
        check(sowilo::render_usage(true).find("--volume-direction-guide") != std::string::npos &&
                  sowilo::render_usage(true).find("lighting-cache") != std::string::npos &&
                  sowilo::render_usage(true).find("or auto") != std::string::npos,
              "volume proposal choices missing from advanced help");
        rejects({"a.json", "--volume-direct-sampling"});
        rejects({"a.json", "--volume-direct-sampling", "bad"});
        rejects({"a.json", "--volume-direct-sampling", "distance-equiangular-mis", "--volume-sampling", "functional"});
        rejects({"a.json", "--volume-direct-sampling", "auto", "--volume-sampling", "functional"});
        for (const auto mode : {"dt", "rt", "rdt", "rrt", "ps-single", "ps-truncated", "ps-recursive", "ps-cmf",
                                "ps-cmf-majorant", "urm"}) {
            for (const auto direct_mode : {"distance-equiangular-mis", "auto"}) {
                const auto option = parse({"a.json", "--volume-direct-sampling", direct_mode, "--transmittance", mode});
                sowilo::validate_volume_direct_sampling(sowilo::RenderSettings{
                    .transmittance = option.transmittance, .volume_direct_sampling = option.volume_direct_sampling});
            }
        }
        for (const auto mode : {"rm-midpoint", "rm-jittered", "urm-biased"}) {
            const auto legacy = parse({"a.json", "--transmittance", mode});
            sowilo::validate_volume_direct_sampling(sowilo::RenderSettings{.transmittance = legacy.transmittance});
            for (const auto direct_mode : {"distance-equiangular-mis", "auto"}) {
                rejects({"a.json", "--volume-direct-sampling", direct_mode, "--transmittance", mode});
                bool host_rejected = false;
                try {
                    sowilo::validate_volume_direct_sampling(sowilo::RenderSettings{
                        .transmittance = legacy.transmittance,
                        .volume_direct_sampling = direct_mode == std::string_view{"auto"}
                                                      ? sowilo::VolumeDirectSamplingKind::Auto
                                                      : sowilo::VolumeDirectSamplingKind::DistanceEquiangularMis});
                } catch (const std::invalid_argument &error) {
                    const auto message = std::string_view(error.what());
                    host_rejected = message.find("unbiased") != std::string_view::npos &&
                                    message.find(direct_mode) != std::string_view::npos;
                }
                check(host_rejected, "C++ caller accepted a biased MIS or auto configuration");
            }
        }
        for (const auto direct_kind :
             {sowilo::VolumeDirectSamplingKind::DistanceEquiangularMis, sowilo::VolumeDirectSamplingKind::Auto}) {
            bool functional_rejected = false;
            try {
                sowilo::validate_volume_direct_sampling(sowilo::RenderSettings{
                    .volume_sampling = sowilo::VolumeSamplingKind::Functional, .volume_direct_sampling = direct_kind});
            } catch (const std::invalid_argument &error) {
                const auto message = std::string_view(error.what());
                functional_rejected =
                    message.find("--volume-sampling collision") != std::string_view::npos &&
                    message.find(sowilo::volume_direct_sampling_name(direct_kind)) != std::string_view::npos;
            }
            check(functional_rejected, "C++ caller accepted functional continuation with MIS or auto");
        }
        for (const auto settings :
             {sowilo::RenderSettings{.volume_direct_sampling = static_cast<sowilo::VolumeDirectSamplingKind>(~0u)},
              sowilo::RenderSettings{.transmittance = static_cast<sowilo::TransmittanceKind>(~0u),
                                     .volume_direct_sampling =
                                         sowilo::VolumeDirectSamplingKind::DistanceEquiangularMis},
              sowilo::RenderSettings{.transmittance = static_cast<sowilo::TransmittanceKind>(~0u),
                                     .volume_direct_sampling = sowilo::VolumeDirectSamplingKind::Auto},
              sowilo::RenderSettings{.volume_direction_guide = static_cast<sowilo::VolumeDirectionGuideKind>(~0u)}}) {
            bool rejected = false;
            try {
                sowilo::validate_volume_direct_sampling(settings);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected, "C++ caller accepted an invalid volume sampling enum");
        }
        check(parse({"a.json", "--volume-direct-sampling", "distance-equiangular-mis", "--volume-sampling",
                     "functional", "--volume-direct-sampling", "collision"})
                      .volume_sampling == sowilo::VolumeSamplingKind::Functional,
              "validate the final direct mode after repeated options");
        check(parse({"a.json", "--volume-direct-sampling", "distance-equiangular-mis", "--transmittance", "rm-midpoint",
                     "--transmittance", "rrt"})
                      .transmittance == sowilo::TransmittanceKind::ResidualRatio,
              "validate the final transmittance after repeated options");
        check(parse({"a.json", "--volume-direct-sampling", "auto", "--volume-sampling", "functional",
                     "--volume-direct-sampling", "collision"})
                      .volume_sampling == sowilo::VolumeSamplingKind::Functional,
              "final collision restores legal functional continuation after auto");
        check(parse({"a.json", "--volume-direct-sampling", "auto", "--transmittance", "urm-biased", "--transmittance",
                     "urm"})
                      .transmittance == sowilo::TransmittanceKind::UnbiasedRayMarching,
              "auto validates the final transmittance after repeated options");
        check(parse({"a.json", "--volume-statistics"}).volume_statistics, "volume query statistics option");
        check(parse({"a.json", "--volume-guide-rate", "4"}).functional.guide_rate == 4, "functional guide rate option");
        check(parse({"a.json", "--volume-guide", "estimator"}).functional.guide ==
                  sowilo::FunctionalGuideKind::Estimator,
              "estimator functional guide option");
        check(parse({"a.json", "--volume-guide", "rrt"}).functional.guide == sowilo::FunctionalGuideKind::Rrt,
              "RRT functional guide option");
        check(parse({"a.json", "--volume-quadrature", "3"}).functional.quadrature_samples == 3,
              "functional quadrature option");
        rejects({"a.json", "--volume-guide-rate", "0"});
        rejects({"a.json", "--volume-quadrature", "0"});
        rejects({"a.json", "--volume-guide", "bad"});
        check(parse({"a.json", "--volume-control", "trilinear-continuous"}).volume_control.kind ==
                  sowilo::VolumeControlKind::TrilinearContinuous,
              "continuous control option");
        check(parse({"a.json", "--volume-control-grid", "voxel8"}).volume_control.grid ==
                  sowilo::VolumeControlGrid::Voxel8,
              "voxel aligned control grid option");
        rejects({"a.json", "--volume-control-grid", "bad"});
        rejects({"a.json", "--volume-control-grid", "voxel8", "--volume-control-resolution", "16"});
        check(parse({"a.json", "--volume-control", "trilinear-discontinuous", "--volume-control-resolution", "16"})
                      .volume_control.resolution == 16,
              "control resolution option");
        rejects({"a.json", "--volume-control", "bad"});
        rejects({"a.json", "--volume-control-resolution", "3"});
        rejects({"a.json", "--volume-control-resolution", "256"});
        rejects({"a.json", "--volume-control-resolution", "0"});
        rejects({"a.json", "--volume-sampling", "bad"});
        rejects({"a.json", "--volume-sampling"});
        check(parse({"a.json", "--manifold-seed-points", "32"}).manifold_seed_points == 32u,
              "configurable manifold surface seed count");
        check(parse({"a.json", "--manifold-method", "sms"}).manifold_method == sowilo::ManifoldMethod::Sms,
              "SMS method is selectable");
        check(parse({"a.json", "--manifold-method", "mnee"}).mnee, "explicit method enables manifold sampling");
        check(parse({"a.json", "--sms-trial-batch", "8"}).sms_trial_batch == 8u, "SMS trial batch");
        check(parse({"a.json", "--manifold-statistics"}).manifold_statistics, "SMS execution statistics");
        rejects({"a.json", "--manifold-method", "unknown"});
        rejects({"a.json", "--sms-trial-batch", "0"});
        rejects({"a.json", "--sms-trial-batch", "65"});
        rejects({"a.json", "--manifold-seed-points", "0"});
        rejects({"a.json", "--manifold-seed-points", "4097"});
        std::cout << "render option tests passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
