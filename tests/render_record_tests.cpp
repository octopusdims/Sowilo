#include "app/render_record.hpp"
#include "app/render_session.hpp"
#include "scene/scene.hpp"
#include "integrator/mega_path.hpp"
#include <runes/ir/pipeline.hpp>
#include <nlohmann/json.hpp>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

void configuration_tests() {
    using namespace sowilo;
    RenderOptions options;
    options.scene = std::filesystem::path{u8"scenes/场景.json"};
    options.width = 320;
    options.height = 240;
    options.volume_direct_sampling = VolumeDirectSamplingKind::Auto;
    options.volume_direction_guide = VolumeDirectionGuideKind::LightingCache;
    options.preview = true;
    options.manifold_seed_points = 32u;
    options.manifold_method = sowilo::ManifoldMethod::Sms;
    options.sms_trial_batch = 7u;
    options.tone.exposure_ev = 2.f;
    HostScene scene;
    scene.film.resolution = {640, 480};
    scene.film.iso = 200.f;
    scene.film.filter.kind = FilterKind::Mitchell;
    scene.camera.kind = CameraKind::Orthographic;
    scene.camera.velocity = {1.f, 2.f, 3.f};
    const OutputPlan plan{.beauty = std::filesystem::path{u8"out/图像.exr"},
                          .record = "out/record.json",
                          .log = "render.log",
                          .aovs = {{Aov::Shadow, "out/shadow.exr"}, {Aov::NsRaw, "out/ns-raw.exr"}}};
    const auto config = render_configuration(options, scene, plan);
    check(config.at("manifold_method") == "sms" && config.at("sms_trial_batch") == 7u, "SMS settings recorded");
    check(config.at("sms_allocation_probes").at("smooth") == 32u &&
              config.at("sms_allocation_probes").at("rough_or_mapped") == 1u,
          "shared smooth and rough allocation policies are recorded");
    check(config.at("manifold_seed_points") == 32u, "manifold seed count recorded for reproducibility");
    const auto path_bytes = std::filesystem::absolute(options.scene).generic_u8string();
    check(config.at("scene") == std::string(path_bytes.begin(), path_bytes.end()), "scene path loses UTF-8 bytes");
    check(config.at("width") == 320 && config.at("height") == 240 &&
              config.at("scene_film").at("resolution") == nlohmann::json::array({640, 480}),
          "resolved raster size and source Film size are conflated");
    check(config.at("scene_film").at("max_component").is_null(), "unbounded Film clamp must be JSON null");
    check(config.at("scene_film").at("iso") == 200.f && config.at("scene_film").at("filter").at("type") == "mitchell" &&
              config.at("camera").at("type") == "orthographic" &&
              config.at("camera").at("velocity") == nlohmann::json::array({1.f, 2.f, 3.f}),
          "source Film and camera metadata changed");
    check(config.at("volume_direct_sampling_requested") == "auto" &&
              config.at("volume_direct_sampling_effective").is_null() &&
              config.at("volume_direction_guide") == "lighting-cache",
          "configuration must keep unresolved sampling choices pending");
    check(config.at("aov") == nlohmann::json::array({"shadow", "ns-raw"}) && config.at("exposure_ev") == 2.f &&
              config.at("scheduling").at("target_ms") == AutoBatchPolicy::budget(true),
          "output choices or preview scheduling metadata changed");

    const auto outputs = render_output_manifest(plan);
    const auto beauty_bytes = plan.beauty.generic_u8string();
    check(outputs.size() == 4 && outputs.at("beauty") == std::string(beauty_bytes.begin(), beauty_bytes.end()) &&
              outputs.at("record") == "out/record.json" && outputs.at("ns-raw") == "out/ns-raw.exr",
          "output manifest loses selected outputs or UTF-8 paths");
    check(!outputs.contains("log") && !outputs.contains("ng"), "manifest includes unselected image outputs");

    scene.film.max_component = 8.f;
    scene.film.resolution.reset();
    options.preview = false;
    const auto headless = render_configuration(options, scene, plan);
    check(headless.at("scene_film").at("max_component") == 8.f && !headless.at("scene_film").contains("resolution") &&
              headless.at("scheduling").at("target_ms") == AutoBatchPolicy::budget(false),
          "finite Film controls or headless scheduling changed");
}

void diagnostics_tests() {
    runes::ir::PreparationDiagnostics recorded;
    recorded.recorded.nodes = 17;
    recorded.expanded.nodes = 23;
    recorded.recording_ms = 4.;
    recorded.expanded_validation_ms = 5.;
    recorded.expansion_sources.push_back({.function = "trace",
                                          .recorded_hash = 123,
                                          .call_site = {.file = "integrator.cpp", .line = 42},
                                          .invocations = 2,
                                          .nodes = 9});
    runes::ir::CompilationDiagnostics compiled;
    compiled.preparation.optimization_enabled = true;
    compiled.preparation.optimized.nodes = 11;
    compiled.preparation.expanded_validation_ms = 6.;
    compiled.preparation.optimizations.copies_propagated = 3;
    compiled.local_storage.mutable_locals = 7;
    const auto unavailable = sowilo::kernel_diagnostics(recorded, compiled);
    check(unavailable.at("recorded").at("nodes") == 17 && unavailable.at("expanded").at("nodes") == 23 &&
              unavailable.at("optimized").at("nodes") == 11 && unavailable.at("copies_propagated") == 3,
          "recording and compilation diagnostic values are conflated");
    check(unavailable.at("finalization_expanded_validation_cpu_ms") == 5. &&
              unavailable.at("compile_input_validation_cpu_ms") == 6. &&
              unavailable.at("spirv_local_storage").at("mutable_locals") == 7,
          "nested phase timings or local-storage counters changed");
    check(unavailable.at("backend_compile_stages").at("spirv_codegen_and_validation_cpu_ms").is_null() &&
              unavailable.at("backend_compile_stages").at("native_pipeline_creation_cpu_ms").is_null() &&
              unavailable.at("backend_compile_stages").at("specialization_cache_hit").is_null(),
          "unsupported backend stages must remain JSON null");
    const auto &source = unavailable.at("expansion_sources").at(0);
    check(source.at("recorded_hash") == 123 && source.at("file") == "integrator.cpp" && source.at("line") == 42,
          "expansion diagnostics lose source attribution");

    compiled.spirv_codegen_and_validation_ms = 0.;
    compiled.native_pipeline_creation_ms = 8.;
    compiled.specialization_cache_hit = false;
    const auto stages = sowilo::kernel_diagnostics(recorded, compiled).at("backend_compile_stages");
    check(stages.at("spirv_codegen_and_validation_cpu_ms") == 0. &&
              stages.at("native_pipeline_creation_cpu_ms") == 8. && stages.at("specialization_cache_hit") == false,
          "reported zero times and cache misses must remain values");
    compiled.specialization_cache_hit = true;
    check(sowilo::kernel_diagnostics(recorded, compiled).at("backend_compile_stages").at("specialization_cache_hit") ==
              true,
          "reported cache hit changed");
    compiled.llvm_lowering_ms = 1.;
    compiled.cpu_object_cache_lookup_ms = 0.;
    compiled.native_codegen_and_link_ms = 2.;
    compiled.cpu_object_cache_hit = true;
    const auto cpu = sowilo::kernel_diagnostics(recorded, compiled).at("backend_compile_stages");
    check(cpu.at("llvm_lowering_cpu_ms") == 1. && cpu.at("cpu_object_cache_lookup_ms") == 0. &&
              cpu.at("native_codegen_and_link_cpu_ms") == 2. && cpu.at("cpu_object_cache_hit") == true &&
              cpu.at("llvm_optimization_cpu_ms").is_null(),
          "a cached CPU object must report lookup/link timings and skipped optimization");
}
} // namespace

int main() {
    try {
        configuration_tests();
        diagnostics_tests();
        sowilo::SmsStatistics counts;
        check(sowilo::manifold_statistics_record(counts).at("solve_success_rate").is_null(),
              "no executed solves must not imply a measured zero success rate");
        counts.session_inverse_jobs = 4u;
        counts.session_inverse_trials = 10u;
        counts.execution[7] = 3u;
        counts.execution[8] = 4u;
        counts.execution[14] = 2u;
        const auto sms = sowilo::manifold_statistics_record(counts);
        check(sms.at("mean_trials") == 2.5 && sms.at("solve_success_rate") == .75,
              "SMS metadata uses the full session denominators");
        check(sms.at("topology_rejections") == 2u, "allocation topology rejections are recorded separately");
        std::cout << "render record contracts passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
