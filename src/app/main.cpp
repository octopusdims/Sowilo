#include "app/options.hpp"
#include "app/preview.hpp"
#include "app/progress.hpp"
#include "app/run_log.hpp"
#include "core/runes.hpp"
#include "renderer.hpp"
#include "sowilo_version.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#ifdef SOWILO_HAS_VULKAN
#include <runes/vulkan.hpp>
#endif
#ifdef SOWILO_HAS_METAL
#include <runes/metal.hpp>
#endif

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
std::expected<runes::Device, runes::Error> create_device(std::string_view backend) {
#ifdef SOWILO_HAS_VULKAN
    if (backend == "vulkan") return runes::vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr});
#endif
#ifdef SOWILO_HAS_METAL
    if (backend == "metal") return runes::metal::create_device();
#endif
    return std::unexpected(runes::Error{.code = runes::ErrorCode::backend_unavailable, .message = "requested backend was not built"});
}
int render(const sowilo::RenderOptions &o, const sowilo::OutputPlan &plan, Clock::time_point start, double validation_ms) {
    using namespace sowilo;
    std::signal(SIGINT, cancel); std::signal(SIGTERM, cancel);
#ifdef SIGBREAK
    std::signal(SIGBREAK, cancel);
#endif
    RunLog log{std::cerr};
    Progress progress{std::cerr, interactive_stderr(), progress_disabled()};
    Json stages = {{"validate_plan", validation_ms}}, batches = Json::array();
    std::string current = "open log";
    std::uint32_t completed = 0;
    double first_image_ms = 0.;
    std::vector<std::string> written;
    auto timing_summary = [&] {
        if (o.show_timing) {
            std::cout << "Stage timings (CPU wall time, ms):\n";
            for (auto &[name, value] : stages.items()) std::cout << "  " << name << ": " << value << '\n';
            std::cout << "  total: " << elapsed(start) << '\n';
        }
    };
    auto stage = [&](const char *name, auto &&work) {
        current = name;
        std::cout << name << "...\n" << std::flush;
        log.record("INFO", "stage", current + " started");
        const auto begin = Clock::now();
        try { work(); }
        catch (...) { stages[name] = elapsed(begin); throw; }
        stages[name] = elapsed(begin);
        log.record("INFO", "stage", current + " completed in " + stages[name].dump() + " ms");
    };
    try {
        log.open(plan.log);
        log.record("INFO", "stage", "validate_plan completed in " + std::to_string(validation_ms) + " ms");
        Json configuration{{"scene", utf8(std::filesystem::absolute(o.scene))}, {"width", o.width}, {"height", o.height},
            {"requested_spp", o.spp}, {"depth", o.depth}, {"seed", o.seed}, {"batch_spp", o.batch_spp},
            {"exposure_ev", o.exposure}, {"backend", o.backend}, {"preview", o.preview}, {"film", film_name(o.film)},
            {"sampler", sampler_name(o.sampler)}, {"light_sampler", light_sampler_name(o.light_sampler)}};
        log.record("INFO", "config", configuration.dump());
        log.record("INFO", "build", std::string("Sowilo ") + SOWILO_REVISION + (SOWILO_REVISION_DIRTY ? " dirty" : "") +
            "; Runes " + SOWILO_RUNES_REVISION + (SOWILO_RUNES_REVISION_DIRTY ? " dirty" : ""));
        log.record("INFO", "plan", "beauty=" + utf8(plan.beauty) + " record=" + utf8(plan.record));
        HostScene host;
        stage("load_scene", [&] { host = load_scene(o.scene); });
        std::optional<runes::Device> device;
        std::unique_ptr<Preview> preview;
        stage("prepare_device", [&] {
            device = check_gpu(create_device(o.backend));
            if (!device->capabilities().ray_tracing) throw std::runtime_error("backend/device lacks hardware ray tracing");
            if (o.preview) preview = std::make_unique<Preview>(*device, o.width, o.height);
        });
        log.record("INFO", "device", std::string(device->name()) + " / " + o.backend);
        std::cout << device->name() << " / " << o.backend << '\n';
        std::unique_ptr<Renderer> renderer;
        stage("prepare_renderer", [&] { renderer = std::make_unique<Renderer>(*device, host, o.width, o.height,
            RenderSettings{o.seed, o.depth, o.sampler, o.light_sampler}); });
        // These are nested details of prepare_renderer, not additional disjoint stages.
        const Json preparation{{"scene_upload_build_cpu_ms", renderer->scene_upload_build_ms()},
            {"as_build_cpu_ms", renderer->as_build_ms()}, {"kernel_compile_cpu_ms", renderer->compile_ms()}};
        log.record("INFO", "prepare_details", preparation.dump());
        bool stopped = false;
        stage("sample", [&] {
            progress.start(o.spp);
            while (completed < o.spp) {
                if (cancelled || (preview && !preview->poll())) { stopped = true; break; }
                const auto batch = renderer->render_batch(std::min(o.batch_spp, o.spp - completed));
                completed = batch.completed_spp;
                if (batches.empty()) first_image_ms = elapsed(start);
                Json record{{"first_sample", batch.first_sample}, {"sample_count", batch.sample_count},
                    {"completed_spp", completed}, {"cpu_ms", batch.cpu_ms}, {"gpu_ms", nullptr}};
                if (batch.gpu_ms) record["gpu_ms"] = *batch.gpu_ms;
                batches.push_back(std::move(record));
                if (preview) {
                    if (!preview->poll()) { stopped = true; break; }
                    (void)preview->present(renderer->film(), o.exposure);
                }
                progress.update(completed);
            }
            progress.finish(completed);
        });
        std::cout << "Render time: " << stages["sample"] << " ms\n";
        if (!completed) {
            log.record("WARN", "run", "cancelled before any completed samples; no images written");
            timing_summary();
            return 130;
        }
        const auto film = renderer->film();
        stage("write_images", [&] {
            if (plan.beauty.has_parent_path()) std::filesystem::create_directories(plan.beauty.parent_path());
            switch (o.film) {
                case FilmFormat::Ppm: write_ppm(plan.beauty, film, o.exposure); break;
                case FilmFormat::Pfm: write_pfm(plan.beauty, film); break;
                case FilmFormat::Exr: write_exr(plan.beauty, film); break;
                case FilmFormat::Png: write_png(plan.beauty, film, o.exposure); break;
            }
            written.push_back(utf8(plan.beauty));
            log.record("INFO", "output", "wrote " + written.back());
        });
        Json metadata = configuration;
        metadata.update({{"format", "sowilo.render"}, {"format_version", 1}, {"spp", completed},
            {"device", device->name()}, {"cancelled", stopped || bool(cancelled)},
            {"sowilo", {{"version", SOWILO_VERSION}, {"commit", SOWILO_REVISION}, {"dirty", SOWILO_REVISION_DIRTY}}},
            {"runes", {{"commit", SOWILO_RUNES_REVISION}, {"dirty", SOWILO_RUNES_REVISION_DIRTY}}},
            {"outputs", {{"beauty", utf8(plan.beauty)}, {"record", utf8(plan.record)}}}});
        Json timing = preparation;
        timing.update({{"scene_load_cpu_ms", stages["load_scene"]}, {"first_completed_batch_cpu_ms", first_image_ms},
            {"total_through_image_output_cpu_ms", elapsed(start)}, {"stages_cpu_ms", stages}, {"batches", batches},
            {"gpu_scope", "whole batch submission including uniform transfer and finite-status readback"},
            {"stage_scope", "disjoint stages; prepare details are nested; JSON serialization/write excluded from this record"}});
        metadata["timing"] = timing;
        stage("write_record", [&] {
            std::ofstream file;
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.open(plan.record, std::ios::binary);
            file << metadata.dump(2) << '\n'; file.close();
            written.push_back(utf8(plan.record));
            log.record("INFO", "output", "wrote " + written.back());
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
        log.record("ERROR", "run", "total " + std::to_string(elapsed(start)) + " ms; stages=" + stages.dump());
        std::cerr << "Sowilo: " << current << " failed: " << e.what() << '\n';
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
        if (cli.command == Command::Render) output = plan_outputs(cli.render, std::filesystem::path(SOWILO_PROJECT_ROOT) / "render.log");
    } catch (const std::exception &e) { std::cerr << "Sowilo: " << e.what() << "\nUse --help for usage.\n"; return 2; }
    try {
        switch (cli.command) {
            case Command::Help: std::cout << render_usage(); return 0;
            case Command::Version:
                std::cout << "Sowilo " << SOWILO_VERSION << " (" << SOWILO_REVISION << (SOWILO_REVISION_DIRTY ? ", dirty" : "")
                    << ") / Runes " << SOWILO_RUNES_REVISION << '\n'; return 0;
            case Command::Validate: {
                const auto scene = load_scene(cli.render.scene);
                std::size_t triangles = 0;
                for (const auto &mesh : scene.meshes) triangles += mesh.triangles.size();
                std::cout << "Valid Sowilo scene: " << scene.meshes.size() << " meshes, " << triangles << " unique triangles, "
                    << scene.instances.size() << " instances, " << scene.materials.size() << " materials\n";
                return 0;
            }
            case Command::DeviceInfo: {
                const auto device = check_gpu(create_device(cli.render.backend));
                std::cout << "Backend: " << cli.render.backend << "\nDevice: " << device.name() << "\nHardware ray tracing: "
                    << (device.capabilities().ray_tracing ? "available" : "unavailable") << '\n'; return 0;
            }
            case Command::Render: return render(cli.render, *output, start, elapsed(start));
        }
    } catch (const std::exception &e) { std::cerr << "Sowilo: " << e.what() << '\n'; return 1; }
    return 1;
}
