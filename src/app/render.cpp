#include "app/render.hpp"
#include "app/device.hpp"
#include "app/film_output.hpp"
#include "app/preview.hpp"
#include "app/progress.hpp"
#include "app/render_record.hpp"
#include "app/render_session.hpp"
#include "app/run_log.hpp"
#include "app/volume_metadata.hpp"
#include "core/numerical_checks.hpp"
#include "core/path.hpp"
#include "core/runes.hpp"
#include "scene/gpu_scene.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "sowilo_version.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <csignal>
#include <cmath>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

namespace sowilo {
namespace {
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
volatile std::sig_atomic_t cancelled = 0;
void cancel(int) { cancelled = 1; }
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
} // namespace

int run_render(const runes::Context &context, RenderOptions o, const std::filesystem::path &default_log,
               Clock::time_point start, double validation_ms) {
    std::signal(SIGINT, cancel);
    std::signal(SIGTERM, cancel);
#ifdef SIGBREAK
    std::signal(SIGBREAK, cancel);
#endif
    RunLog log{std::cerr};
    const auto hide_progress = progress_disabled();
    Progress progress{std::cerr, interactive_stderr(), hide_progress};
    Json stages = {{"validate_plan", validation_ms}}, submissions = Json::array();
    Json preparation_phases = Json::object(), preview_updates = Json::array();
    StartupMetrics startup;
    auto startup_details = [&] {
        const auto metrics = startup.snapshot();
        return Json{{"cpu_operation_ms", metrics.cpu_ms},
                    {"gpu_submission_ms", metrics.gpu_ms},
                    {"counts", metrics.counts},
                    {"scope",
                     "aggregated operations overlap with parent stages and GPU work; do not sum into total wall time"}};
    };
    std::string current = "open log";
    std::string output_target;
    std::uint32_t completed = 0;
    double first_image_ms = 0.;
    std::vector<std::string> written;
    auto timing_summary = [&] {
        if (o.show_timing) {
            std::cout << "Stage timings (CPU wall time, ms):\n";
            for (auto &[name, value] : stages.items()) std::cout << "  " << name << ": " << value << '\n';
            std::cout << "  total: " << elapsed(start) << '\n';
            std::cout << "Preparation phases (nested, ms): " << preparation_phases.dump() << '\n';
            std::cout << "Startup operations: " << startup_details().dump() << '\n';
            double cpu = 0., gpu = 0.;
            bool gpu_available = !submissions.empty();
            for (const auto &batch : submissions) {
                cpu += batch["cpu_ms"].get<double>();
                if (batch["gpu_ms"].is_null())
                    gpu_available = false;
                else
                    gpu += batch["gpu_ms"].get<double>();
            }
            std::cout << "Completed submission CPU: " << cpu << " ms; GPU: ";
            if (gpu_available)
                std::cout << gpu << " ms\n";
            else
                std::cout << "unavailable\n";
            std::cout << "First completed submission from start: ";
            if (!submissions.empty())
                std::cout << first_image_ms << " ms\n";
            else
                std::cout << "unavailable\n";
        }
    };
    auto stage = [&](const char *name, auto &&work) {
        current = name;
        std::cout << name << "...\n" << std::flush;
        log.record("INFO", "stage", current + " started");
        const auto begin = Clock::now();
        try {
            work();
        } catch (...) {
            stages[name] = elapsed(begin);
            throw;
        }
        stages[name] = elapsed(begin);
        log.record("INFO", "stage", current + " completed in " + stages[name].dump() + " ms");
    };
    try {
        HostScene host;
        try {
            stage("load_scene", [&] { host = load_scene(o.scene, &startup); });
        } catch (const std::exception &) {
            try {
                // Scene defaults are unavailable, but failure logs must still respect path conflicts.
                log.open(plan_render_output(o, {}, default_log).log);
            } catch (const std::exception &) {
            }
            throw;
        }
        adopt_scene_render(o, host);
        if (!o.size_set && host.film.resolution) {
            o.width = (*host.film.resolution)[0];
            o.height = (*host.film.resolution)[1];
        }
        current = "plan_output";
        const auto outputs = plan_render_output(o, host, default_log);
        log.open(outputs.log);
        log.record("INFO", "stage", "validate_plan completed in " + std::to_string(validation_ms) + " ms");
        log.record("INFO", "stage", "load_scene completed in " + stages["load_scene"].dump() + " ms");
        Json configuration = render_configuration(o, host, outputs);
        const auto output_manifest = render_output_manifest(outputs);
        log.record("INFO", "config", configuration.dump());
        log.record("INFO", "build",
                   std::string("Sowilo ") + SOWILO_REVISION + (SOWILO_REVISION_DIRTY ? " dirty" : "") + "; Runes " +
                       SOWILO_RUNES_REVISION + (SOWILO_RUNES_REVISION_DIRTY ? " dirty" : ""));
        log.record("INFO", "plan", output_manifest.dump());
        std::optional<runes::Device> device;
        std::unique_ptr<Preview> preview;
        stage("prepare_device", [&] {
            device = check_gpu(create_backend_device(context, o.backend));
            o.backend = backend_name(*device);
            configuration["backend"] = o.backend;
            require_render_capabilities(device->capabilities(), o.preview, !host.instances.empty());
            if (o.preview) preview = std::make_unique<Preview>(*device, o.width, o.height);
        });
        log.record("INFO", "device", std::string(device->name()) + " / " + o.backend);
        std::cout << device->name() << " / " << o.backend << '\n';
        GpuScene gpu_scene;
        RenderResources resources;
        std::unique_ptr<MegaPathIntegrator> renderer;
        const PreparationObserver observe = [&](std::string_view name, std::optional<double> milliseconds,
                                                bool failed) {
            const auto phase = std::string(name);
            if (milliseconds) {
                preparation_phases[phase] = *milliseconds;
                log.record(failed ? "ERROR" : "INFO", "stage",
                           phase + (failed ? " failed after " : " completed in ") + std::to_string(*milliseconds) +
                               " ms");
            } else {
                std::cout << "  " << phase << "...\n" << std::flush;
                log.record("INFO", "stage", phase + " started");
            }
        };
        stage("prepare_renderer", [&] {
            const auto prepare = [&] {
                const RenderSettings &settings = o;
                {
                    PreparationPhase phase{observe, "upload_scene_and_build"};
                    gpu_scene = upload_scene(*device, host, &startup);
                }
                resources = prepare_render_resources(*device, host, settings, observe, &startup);
                const auto resolved_volume = volume_sampling_metadata(
                    o.volume_direct_sampling, o.volume_direction_guide, resources.volume_direct_sampling);
                configuration["volume_direct_sampling_effective"] = *resolved_volume.direct_sampling_effective;
                configuration["volume_direct_sampling_reason"] = resources.volume_direct_sampling_reason;
                if (o.volume_direct_sampling == VolumeDirectSamplingKind::Auto) {
                    if (std::isfinite(resources.volume_optical_depth_bound))
                        configuration["volume_direct_sampling_optical_depth_bound"] =
                            resources.volume_optical_depth_bound;
                    else
                        configuration["volume_direct_sampling_optical_depth_bound"] = nullptr;
                }
                configuration["volume_direction_guide_enabled"] = resources.volume_direction_guide.enabled;
                configuration["volume_direction_guide_angular_enabled"] =
                    resources.volume_direction_guide.angular_enabled;
                log.record("INFO", "volume_sampling", configuration.dump());
                renderer = std::make_unique<MegaPathIntegrator>(*device, gpu_scene, resources, o.width, o.height,
                                                                settings, observe);
            };
            if (preview && o.backend == "cpu") {
                auto pending = std::async(std::launch::async, prepare);
                while (pending.wait_for(std::chrono::milliseconds{0}) != std::future_status::ready) {
                    if (!preview->poll()) cancelled = 1;
                    std::this_thread::sleep_for(std::chrono::milliseconds{5});
                }
                pending.get();
            } else
                prepare();
        });
        log.record("INFO", "startup", startup_details().dump());
        // These are nested details of prepare_renderer, not additional disjoint stages.
        const Json preparation{{"scene_upload_build_cpu_ms", gpu_scene.upload_build_ms},
                               {"as_build_cpu_ms", gpu_scene.as_build_ms},
                               {"kernel_compile_cpu_ms", renderer->compile_ms()}};
        log.record("INFO", "prepare_details", preparation.dump());
        SessionResult session_result;
        stage("sample", [&] {
            bool progress_started = false;
            SessionCallbacks callbacks{.submit = [&](std::uint32_t count) { renderer->submit_batch(count); },
                                       .wait = [&](auto timeout) { return renderer->wait_batch_for(timeout); },
                                       .cancelled = [&] { return bool(cancelled); },
                                       .poll_events = [&] { return !preview || preview->poll(); },
                                       .present = [&] { return preview->present(renderer->gpu_film(), o.tone); },
                                       .completed =
                                           [&](const BatchStatistics &batch) {
                                               completed = batch.completed_spp;
                                               if (submissions.empty()) first_image_ms = elapsed(start);
                                               Json record{{"first_sample", batch.first_sample},
                                                           {"sample_count", batch.sample_count},
                                                           {"completed_spp", completed},
                                                           {"cpu_ms", batch.cpu_ms},
                                                           {"gpu_ms", nullptr},
                                                           {"elapsed_ms", batch.elapsed_ms}};
                                               if (batch.gpu_ms) record["gpu_ms"] = *batch.gpu_ms;
                                               log.record("INFO", "submission", record.dump());
                                               submissions.push_back(std::move(record));
                                           },
                                       .progress =
                                           [&](std::uint32_t samples, bool force) {
                                               if (!progress_started) {
                                                   progress.start(o.spp);
                                                   progress_started = true;
                                               } else
                                                   progress.update(samples, force);
                                           },
                                       .presented =
                                           [&](std::uint32_t samples, double session_ms) {
                                               Json record{{"completed_spp", samples},
                                                           {"sample_elapsed_ms", session_ms},
                                                           {"from_start_ms", elapsed(start)}};
                                               log.record("INFO", "preview", record.dump());
                                               preview_updates.push_back(std::move(record));
                                           },
                                       .presentation_visible = [&] { return preview && preview->drawable_available(); },
                                       .idle = [](auto delay) { std::this_thread::sleep_for(delay); }};
            callbacks.cancel_pending = [&] { return renderer->cancel_pending_batch(); };
            session_result = RenderSession{o.spp, bool(preview), std::move(callbacks)}.run();
            // The final CPU frame is handed off at completion and has no next
            // session tick. Give event polling a chance to paint it before exit.
            if (preview && !session_result.cancelled) (void)preview->poll();
            progress.finish(completed);
        });
        const auto stopped = session_result.cancelled;
        std::cout << "Render time: " << stages["sample"] << " ms\n";
        if (!completed) {
            log.record("WARN", "run", "cancelled before any completed samples; no images written");
            timing_summary();
            return 130;
        }
        if constexpr (numerical_checks) stage("validate_result", [&] { renderer->validate(); });
        const auto film = renderer->film();
        stage("write_images", [&] {
            output_target = utf8_path(outputs.beauty);
            if (outputs.beauty.has_parent_path()) std::filesystem::create_directories(outputs.beauty.parent_path());
            auto write_image = [&](const std::filesystem::path &path, const Film &image, bool diagnostic) {
                output_target = utf8_path(path);
                switch (o.film) {
                case FilmFormat::Ppm:
                    write_ppm(path, image, o.tone, diagnostic);
                    break;
                case FilmFormat::Pfm:
                    write_pfm(path, image);
                    break;
                case FilmFormat::Exr:
                    write_exr(path, image);
                    break;
                case FilmFormat::Png:
                    write_png(path, image, o.tone, diagnostic);
                    break;
                }
                written.push_back(output_target);
                log.record("INFO", "output", "wrote " + written.back());
            };
            write_image(outputs.beauty, film, false);
            for (const auto &aov : outputs.aovs) write_image(aov.path, renderer->aov(aov.kind), true);
            output_target.clear();
        });
        Json metadata = configuration;
        metadata["numerics"] = {{"enabled", numerical_checks}, {"failed_pixels", 0}};
        if (o.manifold_statistics)
            metadata["manifold_statistics"] = manifold_statistics_record(renderer->sms_statistics());
        if (o.volume_statistics) {
            const auto counts = renderer->volume_statistics();
            metadata["volume_statistics"] = {{"coefficient_queries", counts.coefficient_queries},
                                             {"emission_queries", counts.emission_queries},
                                             {"intervals", counts.intervals},
                                             {"direct_attempts", counts.direct_attempts},
                                             {"direct_tracking_events", counts.direct_tracking_events},
                                             {"direct_connections", counts.direct_connections}};
        }
        metadata.update(
            {{"format", "sowilo.render"},
             {"spp", completed},
             {"submitted_spp", session_result.submitted_spp},
             {"displayed_spp", session_result.displayed_spp},
             {"device", device->name()},
             {"cancelled", stopped || bool(cancelled)},
             {"sowilo", {{"version", SOWILO_VERSION}, {"commit", SOWILO_REVISION}, {"dirty", SOWILO_REVISION_DIRTY}}},
             {"runes", {{"commit", SOWILO_RUNES_REVISION}, {"dirty", SOWILO_RUNES_REVISION_DIRTY}}},
             {"outputs", output_manifest}});
        Json timing = preparation;
        timing.update(
            {{"scene_load_cpu_ms", stages["load_scene"]},
             {"first_completed_submission_cpu_ms", first_image_ms},
             {"preparation_phases_cpu_ms", preparation_phases},
             {"startup", startup_details()},
             {"total_through_image_output_cpu_ms", elapsed(start)},
             {"stages_cpu_ms", stages},
             {"submissions", submissions},
             {"preview_updates", preview_updates},
             {"gpu_scope", "sampling submissions including uniform transfers; excludes numerical status readback"},
             {"stage_scope",
              "disjoint stages; prepare details are nested; JSON serialization/write excluded from this record"}});
        metadata["timing"] = timing;
        metadata["kernel_preparation"] =
            kernel_diagnostics(renderer->recording_diagnostics(), renderer->compilation_diagnostics());
        stage("write_record", [&] {
            output_target = utf8_path(outputs.record);
            std::ofstream file;
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.open(outputs.record, std::ios::binary);
            file << metadata.dump(2) << '\n';
            file.close();
            written.push_back(utf8_path(outputs.record));
            log.record("INFO", "output", "wrote " + written.back());
            output_target.clear();
        });
        log.record(stopped || cancelled ? "WARN" : "INFO", "run",
                   std::string(stopped || cancelled ? "cancelled" : "completed") + " at " + std::to_string(completed) +
                       " SPP; total " + std::to_string(elapsed(start)) + " ms");
        timing_summary();
        if (o.show_timing) std::cout << "Nested preparation timings (ms): " << preparation.dump() << '\n';
        for (const auto &path : written) std::cout << "Wrote " << path << '\n';
        return 0;
    } catch (const std::exception &e) {
        progress.finish(completed);
        log.record("ERROR", "stage", current + " failed: " + e.what());
        log.record("ERROR", "run",
                   "total " + std::to_string(elapsed(start)) + " ms; stages=" + stages.dump() +
                       "; preparation=" + preparation_phases.dump() + "; startup=" + startup_details().dump());
        std::cerr << "Sowilo: " << current << " failed: " << e.what() << '\n';
        if (!output_target.empty()) {
            std::cerr << "Failed output: " << output_target << '\n';
            log.record("ERROR", "output", "failed " + output_target);
        }
        for (const auto &path : written) std::cerr << "Written before failure: " << path << '\n';
        timing_summary();
        return 1;
    }
}
} // namespace sowilo
