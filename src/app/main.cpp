#include "app/options.hpp"
#include "app/preview.hpp"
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
#ifdef SOWILO_HAS_VULKAN
#include <runes/vulkan.hpp>
#endif
#ifdef SOWILO_HAS_METAL
#include <runes/metal.hpp>
#endif

namespace {
using Clock = std::chrono::steady_clock;
volatile std::sig_atomic_t cancelled = 0;
void cancel(int) { cancelled = 1; }
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void help() {
    std::cout << "Sowilo — a path tracer built with Runes\n"
        "Usage: sowilo scene.json [--backend vulkan|metal] [--size WIDTH HEIGHT]\n"
        "       [--spp N] [--depth N] [--seed N] [--batch-spp N]\n"
        "       [--exposure EV] [--preview] [--out out/prefix]\n"
        "       sowilo --help | --version | --device-info --backend vulkan|metal\n"
        "       sowilo --validate scene.json\n"
        "Writes linear EXR, displayed PNG and a JSON render record.\n"
        "Close the preview, press Escape or Ctrl+C to save completed samples.\n"
        "Metal supports headless rendering; native preview requires Vulkan.\n";
}
std::expected<runes::Device, runes::Error> create_device(std::string_view backend) {
#ifdef SOWILO_HAS_VULKAN
    if (backend == "vulkan")
        return runes::vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr});
#endif
#ifdef SOWILO_HAS_METAL
    if (backend == "metal") return runes::metal::create_device();
#endif
    return std::unexpected(runes::Error{.code = runes::ErrorCode::backend_unavailable,
        .message = "requested backend was not built"});
}
int render(const sowilo::RenderOptions &options) {
    using namespace sowilo;
    std::signal(SIGINT, cancel);
    std::signal(SIGTERM, cancel);
#ifdef SIGBREAK
    std::signal(SIGBREAK, cancel);
#endif
    const auto start = Clock::now();
    const auto host = load_scene(options.scene);
    const double scene_load_ms = elapsed(start);
    const auto device = check_gpu(create_device(options.backend));
    if (!device.capabilities().ray_tracing)
        throw std::runtime_error("the selected device/backend has no validated hardware ray tracing support");
    std::unique_ptr<Preview> preview;
    if (options.preview) preview = std::make_unique<Preview>(device, options.width, options.height);
    std::cout << device.name() << " / " << options.backend << "\nPreparing "
              << options.width << 'x' << options.height << " scene and kernel...\n" << std::flush;
    Renderer renderer{device, host, options.width, options.height, options.seed, options.depth};
    nlohmann::json batches = nlohmann::json::array();
    double first_image_ms = 0.;
    bool stopped = false;
    while (renderer.completed_spp() < options.spp) {
        if (cancelled || (preview && !preview->poll())) { stopped = true; break; }
        const auto batch = renderer.render_batch(std::min(options.batch_spp, options.spp - renderer.completed_spp()));
        if (batches.empty()) first_image_ms = elapsed(start);
        nlohmann::json record{{"first_sample", batch.first_sample}, {"sample_count", batch.sample_count},
            {"completed_spp", batch.completed_spp}, {"cpu_ms", batch.cpu_ms}, {"gpu_ms", nullptr}};
        if (batch.gpu_ms) record["gpu_ms"] = *batch.gpu_ms;
        batches.push_back(std::move(record));
        std::cout << "\r" << batch.completed_spp << '/' << options.spp << " SPP" << std::flush;
        if (preview) {
            if (!preview->poll()) { stopped = true; break; }
            (void)preview->present(renderer.film(), options.exposure);
        }
    }
    if (!renderer.completed_spp()) {
        std::cout << "\nCancelled before any samples completed; no image was written.\n";
        return 130;
    }
    const Film film = renderer.film(); // Validate raw sums; never clean NaN/Inf at output.
    std::filesystem::create_directories(options.output.has_parent_path() ? options.output.parent_path() : ".");
    auto output = [&](const char *suffix) { auto path = options.output; path += suffix; return path; };
    write_exr(output(".exr"), film);
    write_png(output(".png"), film, options.exposure);
    const auto scene_utf8 = std::filesystem::absolute(options.scene).generic_u8string();
    const nlohmann::json metadata{
        {"format", "sowilo.render"}, {"format_version", 1},
        {"scene", std::string(scene_utf8.begin(), scene_utf8.end())},
        {"width", options.width}, {"height", options.height}, {"seed", options.seed},
        {"spp", renderer.completed_spp()}, {"requested_spp", options.spp}, {"depth", options.depth},
        {"batch_spp", options.batch_spp}, {"exposure_ev", options.exposure},
        {"backend", options.backend}, {"device", device.name()}, {"preview", options.preview},
        {"cancelled", stopped || bool(cancelled)},
        {"sowilo", {{"version", SOWILO_VERSION}, {"commit", SOWILO_REVISION}, {"dirty", SOWILO_REVISION_DIRTY}}},
        {"runes", {{"commit", SOWILO_RUNES_REVISION}, {"dirty", SOWILO_RUNES_REVISION_DIRTY}}},
        {"timing", {{"scene_load_cpu_ms", scene_load_ms}, {"scene_upload_build_cpu_ms", renderer.scene_upload_build_ms()},
            {"as_build_cpu_ms", renderer.as_build_ms()},
            {"kernel_compile_cpu_ms", renderer.compile_ms()}, {"first_completed_batch_cpu_ms", first_image_ms},
            {"total_through_image_output_cpu_ms", elapsed(start)}, {"batches", batches},
            {"gpu_scope", "whole batch submission including uniform transfer and finite-status readback"}}}};
    const auto serialized = metadata.dump(2);
    std::ofstream record(output(".json"), std::ios::binary);
    record.exceptions(std::ios::badbit | std::ios::failbit);
    record << serialized << '\n';
    record.close();
    std::cout << "\nSaved " << output(".exr").string() << ", PNG and render record"
              << (stopped || cancelled ? " (cancelled after a completed batch)" : "") << '\n';
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 1 || (argc == 2 && std::string_view{argv[1]} == "--help")) { help(); return 0; }
        if (argc == 2 && std::string_view{argv[1]} == "--version") {
            std::cout << "Sowilo " << SOWILO_VERSION << " (" << SOWILO_REVISION
                << (SOWILO_REVISION_DIRTY ? ", dirty" : "") << ") / Runes " << SOWILO_RUNES_REVISION << '\n';
            return 0;
        }
        if (argc == 3 && std::string_view{argv[1]} == "--validate") {
            const auto scene = sowilo::load_scene(argv[2]);
            std::size_t triangles = 0;
            for (const auto &mesh : scene.meshes) triangles += mesh.triangles.size();
            std::cout << "Valid Sowilo scene: " << scene.meshes.size() << " meshes, " << triangles
                << " unique triangles, " << scene.instances.size() << " instances, " << scene.materials.size() << " materials\n";
            return 0;
        }
        if (argc == 4 && std::string_view{argv[1]} == "--device-info" && std::string_view{argv[2]} == "--backend") {
            const auto device = sowilo::check_gpu(create_device(argv[3]));
            std::cout << "Backend: " << argv[3] << "\nDevice: " << device.name() << "\nHardware ray tracing: "
                << (device.capabilities().ray_tracing ? "available" : "unavailable") << '\n';
            return 0;
        }
        std::vector<std::string_view> args(argv + 1, argv + argc);
        return render(sowilo::parse_render_options(args));
    } catch (const std::exception &error) {
        std::cerr << "Sowilo: " << error.what() << '\n';
        return 1;
    }
}
