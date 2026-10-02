#include "app/progress.hpp"
#include "app/run_log.hpp"
#include "app/volume_metadata.hpp"
#include "core/preparation.hpp"
#include "core/startup_metrics.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
int main() {
    try {
        using namespace sowilo;
        auto now = Progress::Clock::time_point{};
        std::ostringstream output;
        Progress p{output, false, false, [&] { return now; }};
        p.start(100);
        check(!p.state().eta && output.str().find("ETA --") != std::string::npos, "zero progress");
        now += std::chrono::seconds(8);
        p.update(32);
        check(p.state().eta == 17. && p.state().fraction == .32, "ETA uses completed samples");
        const auto length = output.str().size();
        p.update(33);
        check(output.str().size() > length && output.str().find("33/100 SPP") != std::string::npos &&
                  output.str().find("ETA 16.2s") != std::string::npos,
              "new spp must refresh redirected ETA immediately");
        const auto advanced = output.str().size();
        p.update(33);
        p.update(32);
        check(output.str().size() == advanced, "unchanged or stale samples duplicated progress");
        p.finish(33);
        check(output.str().find("100.0%") == std::string::npos && output.str().back() == '\n', "cancelled progress");
        check(output.str().find('\x1b') == std::string::npos, "redirected ANSI");
        std::ostringstream disabled;
        Progress quiet{disabled, true, true, [&] { return now; }};
        quiet.start(3);
        quiet.finish(3);
        check(disabled.str().empty(), "disabled progress");
        std::ostringstream interactive;
        Progress terminal{interactive, true, false, [&] { return now; }};
        terminal.start(5);
        for (unsigned sample = 1; sample <= 5; ++sample) {
            now += std::chrono::milliseconds(1);
            terminal.update(sample);
            check(interactive.str().find(std::to_string(sample) + "/5 SPP") != std::string::npos,
                  "fast samples were dropped from terminal progress");
        }
        const auto painted = interactive.str().size();
        terminal.finish(5);
        check(interactive.str().size() == painted + 1, "finish duplicated the final sample refresh");
        check(interactive.str().find("100.0%") != std::string::npos && interactive.str().back() == '\n',
              "terminal completion");
        const auto path = std::filesystem::temp_directory_path() /
                          ("sowilo-log-" + std::to_string(Progress::Clock::now().time_since_epoch().count()) + ".log");
        {
            std::ofstream stale(path);
            stale << "stale";
        }
        {
            RunLog log{output};
            log.open(path);
            log.record("INFO", "test", "line\nnext\x1b");
        }
        std::ifstream input(path);
        const std::string text{std::istreambuf_iterator<char>(input), {}};
        input.close();
        std::filesystem::remove(path);
        check(text.find("stale") == std::string::npos && text.find("[INFO] [test] line\\nnext") != std::string::npos,
              "log overwrite and escaping");
        check(text.find('\x1b') == std::string::npos && text.find('Z') != std::string::npos,
              "log timestamp and controls");
        bool rejected = false;
        try {
            RunLog log{output};
            log.open(std::filesystem::temp_directory_path());
        } catch (const std::exception &) {
            rejected = true;
        }
        check(rejected, "log directory accepted as file");
        struct FailingBuffer : std::streambuf {
            int_type overflow(int_type) override { return traits_type::eof(); }
        };
        FailingBuffer buffer;
        std::ostream sink(&buffer);
        sink.exceptions(std::ios::badbit | std::ios::failbit);
        std::ostringstream errors;
        RunLog failing{errors, sink};
        failing.record("INFO", "test", "first failure");
        const auto report = errors.str();
        failing.record("INFO", "test", "second failure");
        check(!report.empty() && errors.str() == report, "log failure reports once and continues");
        unsigned started = 0, ended = 0, failed = 0;
        PreparationObserver observer = [&](std::string_view, std::optional<double> ms, bool error) {
            if (ms) {
                ++ended;
                check(*ms >= 0., "negative preparation timing");
                failed += error;
            } else
                ++started;
        };
        {
            PreparationPhase success{observer, "upload"};
            success.finish();
        }
        try {
            PreparationPhase interrupted{observer, "compile"};
            throw std::runtime_error("compile failure");
        } catch (const std::runtime_error &) {
        }
        check(started == 2 && ended == 2 && failed == 1, "preparation failure loses or duplicates timing");
        StartupMetrics metrics;
        metrics.count("bytes", 5);
        metrics.count("bytes", 7);
        metrics.peak("peak", 8);
        metrics.peak("peak", 3);
        {
            StartupTimer timer{&metrics, "decode"};
            timer.finish();
            timer.finish();
        }
        try {
            StartupTimer timer{&metrics, "failure"};
            throw std::runtime_error("expected");
        } catch (const std::runtime_error &) {
        }
        const auto snapshot = metrics.snapshot();
        check(snapshot.counts.at("bytes") == 12 && snapshot.counts.at("peak") == 8 &&
                  snapshot.cpu_ms.contains("decode") && snapshot.cpu_ms.contains("failure"),
              "startup aggregates must retain repeated and interrupted operations");
        const auto requested_volume = volume_sampling_metadata(VolumeDirectSamplingKind::Auto,
                                                               VolumeDirectionGuideKind::LightingCache);
        check(requested_volume.direct_sampling_requested == "auto" &&
                  !requested_volume.direct_sampling_effective && requested_volume.direction_guide == "lighting-cache",
              "preparation must not invent an effective direct sampling choice");
        for (const auto requested : {VolumeDirectSamplingKind::Collision, VolumeDirectSamplingKind::DistanceEquiangularMis,
                                     VolumeDirectSamplingKind::Auto}) {
            check(!volume_sampling_metadata(requested, VolumeDirectionGuideKind::Phase).direct_sampling_effective,
                  "pre-prepare configuration claims an actual sampling choice");
            for (const auto effective : {VolumeDirectSamplingKind::Collision,
                                         VolumeDirectSamplingKind::DistanceEquiangularMis}) {
                if (requested != VolumeDirectSamplingKind::Auto && requested != effective) continue;
                for (const auto guide : {VolumeDirectionGuideKind::Phase, VolumeDirectionGuideKind::LightingCache}) {
                    const auto prepared = volume_sampling_metadata(requested, guide, effective);
                    check(prepared.direct_sampling_requested == volume_direct_sampling_name(requested) &&
                              prepared.direct_sampling_effective == volume_direct_sampling_name(effective) &&
                              prepared.direction_guide == volume_direction_guide_name(guide),
                          "resolved policy metadata loses the request or actual choice");
                }
            }
        }
        const auto default_volume = volume_sampling_metadata(RenderSettings{}.volume_direct_sampling,
                                                              RenderSettings{}.volume_direction_guide,
                                                              VolumeDirectSamplingKind::Collision);
        check(default_volume.direct_sampling_requested == "collision" &&
                  default_volume.direct_sampling_effective == "collision" && default_volume.direction_guide == "phase",
              "default metadata must retain collision plus phase");
        const auto invalid_volume_metadata = [](VolumeDirectSamplingKind requested, VolumeDirectionGuideKind guide,
                                                std::optional<VolumeDirectSamplingKind> effective) {
            bool rejected = false;
            try {
                (void)volume_sampling_metadata(requested, guide, effective);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected, "inconsistent volume sampling metadata accepted");
        };
        invalid_volume_metadata(VolumeDirectSamplingKind::Auto, VolumeDirectionGuideKind::Phase,
                                VolumeDirectSamplingKind::Auto);
        invalid_volume_metadata(VolumeDirectSamplingKind::Collision, VolumeDirectionGuideKind::Phase,
                                VolumeDirectSamplingKind::DistanceEquiangularMis);
        invalid_volume_metadata(VolumeDirectSamplingKind::DistanceEquiangularMis, VolumeDirectionGuideKind::Phase,
                                VolumeDirectSamplingKind::Collision);
        invalid_volume_metadata(static_cast<VolumeDirectSamplingKind>(~0u), VolumeDirectionGuideKind::Phase, std::nullopt);
        invalid_volume_metadata(VolumeDirectSamplingKind::Auto, static_cast<VolumeDirectionGuideKind>(~0u), std::nullopt);
        invalid_volume_metadata(VolumeDirectSamplingKind::Auto, VolumeDirectionGuideKind::LightingCache,
                                static_cast<VolumeDirectSamplingKind>(~0u));
        std::cout << "app progress and log tests passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
