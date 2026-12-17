#include "scene/scene.hpp"
#include "app/render.hpp"
#include "app/device.hpp"
#include "app/film_output.hpp"
#include "app/preview.hpp"
#include "app/progress.hpp"
#include "app/render_record.hpp"
#include "app/render_loop.hpp"
#include "app/run_log.hpp"
#include "core/numerical_checks.hpp"
#include "core/path.hpp"
#include "core/runes.hpp"
#include "scene/integrator_validation.hpp"
#include "scene/upload_geometry.hpp"
#include "renderer/path_renderer.hpp"
#include "renderer/resources.hpp"
#include "renderer/sppm_renderer.hpp"
#include "sowilo_version.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <csignal>
#include <cmath>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <thread>
#include <variant>
#include <vector>

namespace sowilo {
namespace {
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
using Renderer = std::variant<PathRenderer, SppmRenderer>;
volatile std::sig_atomic_t cancelled = 0;
void cancel(int) { cancelled = 1; }
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct SubmissionTotals {
    double cpu = 0.;
    double gpu = 0.;
    bool gpu_available = false;
};
SubmissionTotals completed_submissions(const Json &submissions) {
    SubmissionTotals totals;
    totals.gpu_available = !submissions.empty();
    for (const auto &batch : submissions) {
        totals.cpu += batch["cpu_ms"].get<double>();
        if (batch["gpu_ms"].is_null())
            totals.gpu_available = false;
        else
            totals.gpu += batch["gpu_ms"].get<double>();
    }
    return totals;
}
void print_timing_summary(const RenderOptions &options, Clock::time_point start, const Json &stages,
                          const Json &preparation_phases, const StartupMetrics &startup, const Json &submissions,
                          double first_image_ms) {
    if (!options.show_timing) return;
    std::cout << "Stage timings (CPU wall time, ms):\n";
    for (const auto &[name, value] : stages.items()) std::cout << "  " << name << ": " << value << '\n';
    std::cout << "  total: " << elapsed(start) << '\n';
    std::cout << "Preparation phases (nested, ms): " << preparation_phases.dump() << '\n';
    std::cout << "Startup operations: " << startup_diagnostics(startup).dump() << '\n';
    const auto totals = completed_submissions(submissions);
    std::cout << "Completed submission CPU: " << totals.cpu << " ms; GPU: ";
    if (totals.gpu_available)
        std::cout << totals.gpu << " ms\n";
    else
        std::cout << "unavailable\n";
    std::cout << "First completed submission from start: ";
    if (!submissions.empty())
        std::cout << first_image_ms << " ms\n";
    else
        std::cout << "unavailable\n";
}
// output_target names the file in progress so a thrown write can report it.
// written collects files that finished.
void write_render_images(const RenderOptions &options, const OutputPlan &outputs, const Film &film,
                         const Renderer &renderer, RunLog &log, std::string &output_target,
                         std::vector<std::string> &written) {
    output_target = utf8_path(outputs.beauty);
    if (outputs.beauty.has_parent_path()) std::filesystem::create_directories(outputs.beauty.parent_path());
    const auto write_image = [&](const std::filesystem::path &path, const Film &image, bool diagnostic) {
        output_target = utf8_path(path);
        switch (options.film) {
        case FilmFormat::Ppm:
            write_ppm(path, image, options.tone, diagnostic);
            break;
        case FilmFormat::Pfm:
            write_pfm(path, image);
            break;
        case FilmFormat::Exr:
            write_exr(path, image);
            break;
        case FilmFormat::Png:
            write_png(path, image, options.tone, diagnostic);
            break;
        }
        written.push_back(output_target);
        log.record("INFO", "output", "wrote " + written.back());
    };
    write_image(outputs.beauty, film, false);
    for (const auto &aov : outputs.aovs) write_image(aov.path, std::get<PathRenderer>(renderer).aov(aov.kind), true);
    output_target.clear();
}
void record_integrator(Json &metadata, const Renderer &renderer) {
    if (const auto *path = std::get_if<PathRenderer>(&renderer)) {
        metadata["kernel_preparation"] =
            kernel_diagnostics(path->recording_diagnostics(), path->compilation_diagnostics());
        return;
    }
    const auto &sppm = std::get<SppmRenderer>(renderer);
    Json kernels = Json::object();
    for (const auto &kernel : sppm.diagnostics())
        kernels[kernel.name] = kernel_diagnostics(kernel.recording, kernel.compilation);
    metadata["kernel_preparation"] = {{"kernels", std::move(kernels)}};
    const auto stats = sppm.statistics();
    metadata["sppm"].update({{"initial_radius", stats.initial_radius},
                             {"mean_radius", stats.mean_radius},
                             {"photons_per_iteration", stats.photons_per_iteration},
                             {"emitted_photons", stats.emitted_photons},
                             {"photon_hits", stats.photon_hits},
                             {"buffer_bytes", stats.buffer_bytes},
                             {"submission_count", stats.submission_count},
                             {"dispatch_count", stats.dispatch_count},
                             {"dependency_count", stats.dependency_count},
                             {"stage_ms", stats.stage_ms}});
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
    std::string current = "open log";
    std::string output_target;
    std::uint32_t completed = 0;
    double first_image_ms = 0.;
    std::vector<std::string> written;
    const auto timing_summary = [&] {
        print_timing_summary(o, start, stages, preparation_phases, startup, submissions, first_image_ms);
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
        if (o.integrator == IntegratorKind::Sppm || o.mnee)
            stage("validate_integrator", [&] { validate_integrator(host, o); });
        std::optional<runes::Device> device;
        std::unique_ptr<Preview> preview;
        stage("prepare_device", [&] {
            device = check_runes(create_backend_device(context, o.backend));
            o.backend = backend_name(*device);
            configuration["backend"] = o.backend;
            require_render_capabilities(device->capabilities(), o.preview, !host.instances.empty());
            if (o.preview) preview = std::make_unique<Preview>(*device, o.width, o.height);
        });
        log.record("INFO", "device", Json{{"name", std::string(device->name())}, {"backend", o.backend}}.dump());
        std::cout << device->name() << " / " << o.backend << '\n';
        GeometryResources geometry;
        RenderResources resources;
        std::optional<Renderer> renderer;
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
                const bool consume_geometry = o.backend == "cpu" && host.instances.size() >= 1'000'000;
                if (consume_geometry) {
                    resources = prepare_render_resources(*device, host, settings, observe, &startup);
                    host.environment.reset();
                    host.camera_environment.reset();
                    std::vector<ImageTexture>().swap(host.images);
                    std::vector<Volume>().swap(host.volumes);
                }
                {
                    PreparationPhase phase{observe, "upload_scene_and_build"};
                    geometry = consume_geometry ? upload_scene_consuming_geometry(*device, host, &startup)
                                                : upload_scene(*device, host, &startup);
                }
                if (!consume_geometry)
                    resources = prepare_render_resources(*device, host, settings, observe, &startup);
                if (settings.integrator == IntegratorKind::Sppm)
                    renderer.emplace(std::in_place_type<SppmRenderer>, *device, geometry, resources, o.width, o.height,
                                     settings, observe);
                else
                    renderer.emplace(std::in_place_type<PathRenderer>, *device, geometry, resources, o.width, o.height,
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
        log.record("INFO", "startup", startup_diagnostics(startup).dump());
        // These are nested details of prepare_renderer, not additional disjoint stages.
        const Json preparation{
            {"scene_upload_build_cpu_ms", geometry.upload_build_ms},
            {"as_build_cpu_ms", geometry.as_build_ms},
            {"kernel_compile_cpu_ms", std::visit([](const auto &r) { return r.compile_ms(); }, *renderer)}};
        log.record("INFO", "prepare_details", preparation.dump());
        SessionResult session_result;
        stage("sample", [&] {
            bool progress_started = false;
            SessionCallbacks callbacks{
                .submit = [&](std::uint32_t count) { std::visit([&](auto &r) { r.submit_batch(count); }, *renderer); },
                .wait =
                    [&](auto timeout) {
                        return std::visit([&](auto &r) { return r.wait_batch_for(timeout); }, *renderer);
                    },
                .cancelled = [&] { return bool(cancelled); },
                .poll_events = [&] { return !preview || preview->poll(); },
                .present =
                    [&] {
                        return std::visit([&](const auto &r) { return preview->present(r.film_view(), o.tone); },
                                          *renderer);
                    },
                .completed =
                    [&](const BatchStatistics &batch) {
                        completed = batch.completed_spp;
                        if (submissions.empty()) first_image_ms = elapsed(start);
                        auto record = render_submission_record(batch);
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
                .idle = [](auto delay) { std::this_thread::sleep_for(delay); },
                .max_batch_size = o.integrator == IntegratorKind::Sppm ? 1u : AutoBatchPolicy::max_samples};
            session_result = RenderLoop{o.spp, bool(preview), std::move(callbacks)}.run();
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
        if constexpr (numerical_checks)
            stage("validate_result", [&] { std::visit([](const auto &r) { r.validate(); }, *renderer); });
        const auto film = std::visit([](const auto &r) { return r.film(); }, *renderer);
        stage("write_images", [&] { write_render_images(o, outputs, film, *renderer, log, output_target, written); });
        Json metadata = configuration;
        metadata["numerics"] = {{"enabled", numerical_checks}, {"failed_pixels", 0}};

        if (o.mnee && o.mnee_statistics)
            metadata["mnee_statistics"] = std::get<PathRenderer>(*renderer).manifold_statistics();
        if (o.volume_statistics) {
            const auto counts = std::get<PathRenderer>(*renderer).volume_statistics();
            metadata["volume_statistics"] = {{"coefficient_queries", counts.queries.coefficient_queries},
                                             {"emission_queries", counts.queries.emission_queries},
                                             {"intervals", counts.queries.intervals},
                                             {"direct_tracking_events", counts.tracking.direct_tracking_events},
                                             {"direct_connections", counts.connections.direct_connections}};
            if (o.color_mode == ColorMode::Spectral) {
                metadata["volume_statistics"]["cell_fallbacks"] = counts.queries.cell_fallbacks;
                metadata["volume_statistics"]["candidate_events"] = counts.queries.candidate_events;
            }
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
             {"startup", startup_diagnostics(startup)},
             {"total_through_image_output_cpu_ms", elapsed(start)},
             {"stages_cpu_ms", stages},
             {"submissions", submissions},
             {"preview_updates", preview_updates},
             {"gpu_scope", "sampling submissions including uniform transfers; excludes numerical status readback"},
             {"stage_scope",
              "disjoint stages; prepare details are nested; JSON serialization/write excluded from this record"}});
        metadata["timing"] = timing;
        record_integrator(metadata, *renderer);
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
                   "total " + std::to_string(elapsed(start)) + " ms; stages=" + stages.dump() + "; preparation=" +
                       preparation_phases.dump() + "; startup=" + startup_diagnostics(startup).dump());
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
