#include "app/device.hpp"
#include "app/options.hpp"
#include "app/preview.hpp"
#include "app/progress.hpp"
#include "app/run_log.hpp"
#include "app/volume_metadata.hpp"
#include "app/render_session.hpp"
#include "core/runes.hpp"
#include "scene/gpu_scene.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "sowilo_version.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
volatile std::sig_atomic_t cancelled = 0;
void cancel(int) { cancelled = 1; }
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
std::string utf8(const std::filesystem::path &path) {
    const auto bytes = path.generic_u8string();
    return {bytes.begin(), bytes.end()};
}
Json kernel_diagnostics(const sowilo::MegaPathIntegrator &renderer) {
    const auto &record = renderer.recording_diagnostics();
    const auto &compile = renderer.compilation_diagnostics();
    const auto &prepared = compile.preparation;
    auto metrics = [](const runes::ir::StageMetrics &m) {
        return Json{{"functions", m.functions}, {"nodes", m.nodes}, {"blocks", m.blocks},
                    {"statements", m.statements}, {"parameters", m.parameters}, {"locals", m.locals},
                    {"private_array_declarations", m.private_allocations}, {"private_array_declared_bytes", m.private_bytes},
                    {"shared_array_declarations", m.shared_allocations}, {"shared_array_declared_bytes", m.shared_bytes}};
    };
    Json sources = Json::array();
    for (const auto &source : record.expansion_sources)
        sources.push_back({{"function", source.function}, {"recorded_hash", source.recorded_hash},
                           {"invocations", source.invocations}, {"nodes", source.nodes},
                           {"statements", source.statements}, {"private_array_declarations", source.private_allocations},
                           {"file", source.call_site.file}, {"line", source.call_site.line}});
    const auto &optimized = prepared.optimizations;
    return {{"version", prepared.version}, {"optimization_enabled", prepared.optimization_enabled},
            {"recorded", metrics(record.recorded)}, {"expanded", metrics(record.expanded)},
            {"optimized", metrics(prepared.optimized)}, {"expansion_sources", sources},
            {"constants_folded", optimized.constants_folded}, {"copy_candidates", optimized.copy_candidates},
            {"copies_propagated", optimized.copies_propagated},
            {"constant_branches_removed", optimized.branches_removed}, {"dead_nodes_removed", optimized.dead_nodes_removed},
            {"recording_cpu_ms", record.recording_ms},
            {"record_validation_cpu_ms", record.record_validation_ms}, {"expansion_cpu_ms", record.expansion_ms},
            {"finalization_expanded_validation_cpu_ms", record.expanded_validation_ms},
            {"compile_input_validation_cpu_ms", prepared.expanded_validation_ms},
            {"optimization_cpu_ms", prepared.optimization_ms}, {"optimized_validation_cpu_ms", prepared.optimized_validation_ms},
            {"backend_lowering_and_compile_cpu_ms", compile.backend_lowering_ms},
            {"backend_compile_stages", {
                {"spirv_codegen_and_validation_cpu_ms", compile.spirv_codegen_and_validation_ms
                    ? Json(*compile.spirv_codegen_and_validation_ms) : Json(nullptr)},
                {"native_pipeline_creation_cpu_ms", compile.native_pipeline_creation_ms
                    ? Json(*compile.native_pipeline_creation_ms) : Json(nullptr)},
                {"specialization_cache_hit", compile.specialization_cache_hit
                    ? Json(*compile.specialization_cache_hit) : Json(nullptr)},
                {"scope", "Current Vulkan compute compile request: compile_spirv validation/generation/assembly and synchronous vkCreateComputePipelines creation; not driver-internal compiler-only time. Other backends/unexecuted stages are null; inclusive parent also includes mutex/module/layout work."}}},
            {"backend_cache_lookup_reported", compile.backend_cache_lookup}, {"backend_cache_hit", compile.backend_cache_hit},
            {"spirv_local_storage", {{"supported", compile.local_storage.supported},
                                     {"enabled", compile.local_storage.enabled},
                                     {"control_flow_fallback", compile.local_storage.control_flow_fallback},
                                     {"eligible", compile.local_storage.eligible},
                                     {"lowered", compile.local_storage.lowered},
                                     {"retained", compile.local_storage.retained},
                                     {"mutable_locals", compile.local_storage.mutable_locals},
                                     {"function_variables", compile.local_storage.function_variables},
                                     {"scope", "Lowered IR local bindings and emitted SPIR-V Function variables (including arrays and effect-result storage); not registers, spills or bytes"}}},
            {"storage_scope", "IR array declarations; not measured registers, spills or device memory"}};
}
int render(const runes::Context &context, sowilo::RenderOptions o, const sowilo::OutputPlan &plan,
           Clock::time_point start, double validation_ms) {
    using namespace sowilo;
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
        log.open(plan.log);
        log.record("INFO", "stage", "validate_plan completed in " + std::to_string(validation_ms) + " ms");
        HostScene host;
        stage("load_scene", [&] { host = load_scene(o.scene, &startup); });
        if (!o.size_set && host.film.resolution) {
            o.width = (*host.film.resolution)[0];
            o.height = (*host.film.resolution)[1];
        }
        Json configuration{{"scene", utf8(std::filesystem::absolute(o.scene))},
                           {"width", o.width},
                           {"height", o.height},
                           {"requested_spp", o.spp},
                           {"depth", o.depth},
                           {"seed", o.seed},
                           {"exposure_ev", o.tone.exposure_ev},
                           {"tone_mapping", tone_mapping_name(o.tone.mapping)},
                           {"backend", o.backend},
                           {"preview", o.preview},
                           {"film", film_name(o.film)},
                           {"sampler", sampler_name(o.sampler)},
                           {"light_sampler", light_sampler_name(o.light_sampler)},
                           {"mnee", o.mnee},
                           {"transmittance", transmittance_name(o.transmittance)},
                           {"volume_sampling", volume_sampling_name(o.volume_sampling)},
                           {"volume_direct_sampling", volume_direct_sampling_name(o.volume_direct_sampling)}};
        const auto requested_volume = volume_sampling_metadata(o.volume_direct_sampling, o.volume_direction_guide);
        configuration["volume_direct_sampling_requested"] = requested_volume.direct_sampling_requested;
        configuration["volume_direct_sampling_effective"] = nullptr;
        configuration["volume_direction_guide"] = requested_volume.direction_guide;
        configuration["transmittance_parameters"] = {{"ray_steps", o.ray_marching_steps},
                                                     {"series_order", series_order_name(o.series_order)}};
        configuration["functional_sampling"] = {{"guide_rate", o.functional.guide_rate},
                                                {"quadrature_samples", o.functional.quadrature_samples},
                                                {"guide", functional_guide_name(o.functional.guide)}};
        configuration["volume_control"] = {{"kind", volume_control_name(o.volume_control.kind)},
                                           {"resolution", o.volume_control.resolution},
                                           {"grid", volume_control_grid_name(o.volume_control.grid)}};
        configuration["scene_film"] = {
            {"iso", host.film.iso}, {"white_balance", host.film.white_balance}, {"max_component", nullptr}};
        if (std::isfinite(host.film.max_component))
            configuration["scene_film"]["max_component"] = host.film.max_component;
        if (host.film.resolution) configuration["scene_film"]["resolution"] = *host.film.resolution;
        const auto &filter = host.film.filter;
        const std::array filter_names{"box", "tent", "gaussian", "mitchell"};
        configuration["scene_film"]["filter"] = {{"type", filter_names.at(static_cast<unsigned>(filter.kind))},
                                                 {"radius", filter.radius},
                                                 {"alpha", filter.alpha},
                                                 {"b", filter.b},
                                                 {"c", filter.c}};
        const std::array camera_names{"perspective", "orthographic", "panorama"};
        configuration["camera"] = {
            {"type", camera_names.at(static_cast<unsigned>(host.camera.kind))},
            {"shutter_open", host.camera.shutter_open},
            {"shutter_close", host.camera.shutter_close},
            {"velocity", {host.camera.velocity.x, host.camera.velocity.y, host.camera.velocity.z}}};
        configuration["scheduling"] = {{"mode", "automatic"},
                                       {"first_spp", 1},
                                       {"max_spp", AutoBatchPolicy::max_samples},
                                       {"target_ms", AutoBatchPolicy::budget(o.preview)},
                                       {"smoothing", AutoBatchPolicy::smoothing},
                                       {"max_growth", 2},
                                       {"poll_ms", RenderSession::poll_interval.count()},
                                       {"preview_hz", RenderSession::preview_hz},
                                       {"progress_ms", RenderSession::progress_interval.count()}};
        configuration["aov"] = Json::array();
        configuration["validate_numerics"] = o.validate_numerics;
        Json output_manifest{{"beauty", utf8(plan.beauty)}, {"record", utf8(plan.record)}};
        for (const auto &aov : plan.aovs) {
            const auto name = aov_names[static_cast<unsigned>(aov.kind)];
            configuration["aov"].push_back(name);
            output_manifest[std::string(name)] = utf8(aov.path);
        }
        log.record("INFO", "config", configuration.dump());
        log.record("INFO", "build",
                   std::string("Sowilo ") + SOWILO_REVISION + (SOWILO_REVISION_DIRTY ? " dirty" : "") + "; Runes " +
                       SOWILO_RUNES_REVISION + (SOWILO_RUNES_REVISION_DIRTY ? " dirty" : ""));
        log.record("INFO", "plan", output_manifest.dump());
        std::optional<runes::Device> device;
        std::unique_ptr<Preview> preview;
        stage("prepare_device", [&] {
            device = check_gpu(create_backend_device(context, o.backend));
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
            const RenderSettings settings{.seed = o.seed,
                                          .depth = o.depth,
                                          .sampler = o.sampler,
                                          .light_sampler = o.light_sampler,
                                          .aovs = o.aovs,
                                          .validate_numerics = o.validate_numerics,
                                          .transmittance = o.transmittance,
                                          .volume_sampling = o.volume_sampling,
                                          .volume_statistics = o.volume_statistics,
                                          .functional = o.functional,
                                          .volume_control = o.volume_control,
                                          .ray_marching_steps = o.ray_marching_steps,
                                          .series_order = o.series_order,
                                          .mnee = o.mnee,
                                          .volume_direct_sampling = o.volume_direct_sampling,
                                          .volume_direction_guide = o.volume_direction_guide};
            {
                PreparationPhase phase{observe, "upload_scene_and_build"};
                gpu_scene = upload_scene(*device, host, &startup);
            }
            resources = prepare_render_resources(*device, host, settings, observe, &startup);
            const auto resolved_volume = volume_sampling_metadata(
                o.volume_direct_sampling, o.volume_direction_guide, resources.volume_direct_sampling);
            configuration["volume_direct_sampling_effective"] = *resolved_volume.direct_sampling_effective;
            configuration["volume_direct_sampling_reason"] = resources.volume_direct_sampling_reason;
            if(o.volume_direct_sampling==VolumeDirectSamplingKind::Auto) {
                if(std::isfinite(resources.volume_optical_depth_bound))
                    configuration["volume_direct_sampling_optical_depth_bound"] = resources.volume_optical_depth_bound;
                else configuration["volume_direct_sampling_optical_depth_bound"] = nullptr;
            }
            configuration["volume_direction_guide_enabled"] = resources.volume_direction_guide.enabled;
            configuration["volume_direction_guide_angular_enabled"] = resources.volume_direction_guide.angular_enabled;
            log.record("INFO", "volume_sampling", configuration.dump());
            renderer = std::make_unique<MegaPathIntegrator>(*device, gpu_scene, resources, o.width, o.height, settings,
                                                            observe);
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
                                       .presentation_visible = [&] {
                                           return preview && preview->drawable_available();
                                       },
                                       .idle = [](auto delay) { std::this_thread::sleep_for(delay); }};
            session_result = RenderSession{o.spp, bool(preview), std::move(callbacks)}.run();
            progress.finish(completed);
        });
        const auto stopped = session_result.cancelled;
        std::cout << "Render time: " << stages["sample"] << " ms\n";
        if (!completed) {
            log.record("WARN", "run", "cancelled before any completed samples; no images written");
            timing_summary();
            return 130;
        }
        std::uint32_t failed_pixels = 0;
        if (o.validate_numerics)
            stage("validate_result", [&] { renderer->validate(); });
        else
            stage("check_numerics", [&] {
                failed_pixels = renderer->numerical_failure_pixels();
                if (failed_pixels) {
                    const auto message = "numerical failures affected " + std::to_string(failed_pixels) +
                                         " pixels; output contains truncated or discarded paths";
                    log.record("WARN", "numerics", message);
                    std::cerr << "Sowilo warning: " << message << '\n';
                }
            });
        const auto film = renderer->film();
        stage("write_images", [&] {
            output_target = utf8(plan.beauty);
            if (plan.beauty.has_parent_path()) std::filesystem::create_directories(plan.beauty.parent_path());
            auto write_image = [&](const std::filesystem::path &path, const Film &image, bool diagnostic) {
                output_target = utf8(path);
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
            write_image(plan.beauty, film, false);
            for (const auto &aov : plan.aovs) write_image(aov.path, renderer->aov(aov.kind), true);
            output_target.clear();
        });
        Json metadata = configuration;
        metadata["numerics"] = {{"failed_pixels", failed_pixels}};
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
             {"format_version", 2},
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
        metadata["kernel_preparation"] = kernel_diagnostics(*renderer);
        stage("write_record", [&] {
            output_target = utf8(plan.record);
            std::ofstream file;
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.open(plan.record, std::ios::binary);
            file << metadata.dump(2) << '\n';
            file.close();
            written.push_back(utf8(plan.record));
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
} // namespace

int main(int argc, char **argv) {
    using namespace sowilo;
    const auto start = Clock::now();
    CliOptions cli;
    std::optional<OutputPlan> output;
    try {
        std::vector<std::string_view> args(argv + 1, argv + argc);
        cli = parse_cli(args);
        if (cli.command == Command::Render)
            output = plan_outputs(cli.render, std::filesystem::path(SOWILO_PROJECT_ROOT) / "render.log");
    } catch (const std::exception &e) {
        std::cerr << "Sowilo: " << e.what() << "\nUse --help for usage.\n";
        return 2;
    }
    try {
        runes::Context context;
        register_native_backends(context);
        if (cli.command == Command::Render || cli.command == Command::DeviceInfo)
            cli.render.backend = select_backend(context, cli.render.backend);
        switch (cli.command) {
        case Command::Help:
            std::cout << render_usage();
            return 0;
        case Command::HelpAll:
            std::cout << render_usage(true);
            return 0;
        case Command::Version:
            std::cout << "Sowilo " << SOWILO_VERSION << " (" << SOWILO_REVISION
                      << (SOWILO_REVISION_DIRTY ? ", dirty" : "") << ") / Runes " << SOWILO_RUNES_REVISION << '\n';
            return 0;
        case Command::Validate: {
            const auto scene = load_scene(cli.render.scene);
            std::size_t triangles = 0;
            for (const auto &mesh : scene.meshes) triangles += mesh.triangles.size();
            std::cout << "Valid Sowilo scene: " << scene.meshes.size() << " meshes, " << triangles
                      << " unique triangles, " << scene.instances.size() << " instances, " << scene.materials.size()
                      << " materials\n";
            return 0;
        }
        case Command::DeviceInfo: {
            const auto device = check_gpu(create_backend_device(context, cli.render.backend));
            std::cout << "Backend: " << cli.render.backend << "\nDevice: " << device.name()
                      << "\nHardware ray tracing: " << (device.capabilities().ray_tracing ? "available" : "unavailable")
                      << '\n';
            return 0;
        }
        case Command::Render:
            return render(context, cli.render, *output, start, elapsed(start));
        }
    } catch (const std::exception &e) {
        std::cerr << "Sowilo: " << e.what() << '\n';
        return 1;
    }
    return 1;
}
