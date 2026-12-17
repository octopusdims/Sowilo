#include <runes/runtime/diagnostics.hpp>
#include "app/render_record.hpp"
#include "app/render_loop.hpp"
#include "core/startup_metrics.hpp"
#include "scene/scene.hpp"
#include "renderer/path_renderer.hpp"
#include <runes/ir/passes/pipeline.hpp>
#include <nlohmann/json.hpp>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

void runtime_record_tests() {
    using namespace sowilo;
    StartupMetrics metrics;
    metrics.cpu("decode", 1.5);
    metrics.cpu("decode", 2.5);
    metrics.gpu("upload", 3.);
    metrics.count("pixels", 12);
    const auto startup = startup_diagnostics(metrics);
    check(startup.at("cpu_operation_ms").at("decode") == 4. && startup.at("gpu_submission_ms").at("upload") == 3. &&
              startup.at("counts").at("pixels") == 12,
          "startup records must preserve accumulated timings and counts");
    metrics.count("pixels", 2);
    check(startup.at("counts").at("pixels") == 12 && startup_diagnostics(metrics).at("counts").at("pixels") == 14,
          "startup records must be independent snapshots");
    BatchStatistics batch{.first_sample = 4, .sample_count = 8, .completed_spp = 12, .cpu_ms = 1.5, .elapsed_ms = 7.};
    const auto record = render_submission_record(batch);
    check(record.at("first_sample") == 4 && record.at("sample_count") == 8 && record.at("completed_spp") == 12 &&
              record.at("cpu_ms") == 1.5 && record.at("elapsed_ms") == 7.,
          "submission records must preserve sample ranges and distinct timing scopes");
    check(record.at("gpu_ms").is_null(), "unavailable GPU timing must remain null");
    batch.gpu_ms = 0.;
    check(render_submission_record(batch).at("gpu_ms") == 0., "measured zero GPU time must not become null");
}

void configuration_tests() {
    using namespace sowilo;
    RenderOptions options;
    options.scene = std::filesystem::path{u8"scenes/场景.json"};
    options.cpu_threads = 3;
    options.width = 320;
    options.height = 240;
    options.preview = true;
    options.color_mode = ColorMode::Spectral;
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
    check(config.at("color_mode") == "spectral", "record omits the effective color mode");
    check(config.at("integrator") == "path" && !config.contains("sppm"), "path record has SPPM fields");
    const auto &spectral = config.at("spectral");
    check(spectral.at("wavelength_range_nm") == nlohmann::json::array({360, 830}) &&
              spectral.at("wavelength_sampler") == "uniform" &&
              spectral.at("rgb_reconstruction") == "rgb2spec-srgb-64-v1",
          "record omits wavelength sampling or reconstruction provenance");
    for (const auto key : {"manifold_method", "manifold_seed_points", "sms_trial_batch", "sms_allocation_probes",
                           "transmittance_parameters", "functional_sampling", "ir_optimization", "volume_sampling",
                           "volume_direct_sampling", "volume_direction_guide", "volume_control",
                           "volume_direct_sampling_requested", "volume_direct_sampling_effective"})
        check(!config.contains(key), "baseline record exposes experiment-only configuration");
    check(config.at("cpu") == nlohmann::json{{"requested_threads", 3}},
          "CPU configuration must retain threads without experimental cache settings");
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
    check(config.at("aov") == nlohmann::json::array({"shadow", "ns-raw"}) && config.at("exposure_ev") == 2.f &&
              config.at("scheduling").at("target_ms") == render_batch_budget(true),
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
              headless.at("scheduling").at("target_ms") == render_batch_budget(false),
          "finite Film controls or headless scheduling changed");
    options.color_mode = ColorMode::Rgb;
    options.integrator = IntegratorKind::Sppm;
    const auto sppm = render_configuration(options, {}, {});
    check(sppm.at("integrator") == "sppm" && sppm.at("sppm").at("photons_per_iteration") == 320 * 240 &&
              sppm.at("sppm").at("initial_radius").is_null() && sppm.at("sppm").at("sppm_alpha") == 2.f / 3.f &&
              sppm.at("scheduling").at("max_spp") == 1 && !sppm.at("scheduling").contains("target_ms"),
          "SPPM defaults must refer to the effective raster and complete iterations");
}

void diagnostics_tests() {
    runes::PreparationDiagnostics recorded;
    recorded.recorded.nodes = 17;
    recorded.expanded.nodes = 23;
    recorded.recording_ms = 4.;
    recorded.finalization_validation_ms = 5.;
    recorded.expansion_sources.push_back({.function = "trace",
                                          .recorded_hash = 123,
                                          .call_site = {.file = "integrator.cpp", .line = 42},
                                          .invocations = 2,
                                          .nodes = 9});
    runes::CompilationDiagnostics compiled;
    compiled.preparation.optimization_enabled = true;
    compiled.preparation.optimized.nodes = 11;
    compiled.preparation.expanded_validation_ms = 6.;
    compiled.preparation.optimizations.copies_propagated = 3;
    compiled.preparation.optimizations.table_components_folded = 4;
    compiled.preparation.optimizations.value_classes_specialized = 2;
    compiled.preparation.optimizations.budget_fallbacks = 1;
    compiled.local_storage.mutable_locals = 7;
    const auto unavailable = sowilo::kernel_diagnostics(recorded, compiled);
    check(unavailable.at("recorded").at("nodes") == 17 && unavailable.at("expanded").at("nodes") == 23 &&
              unavailable.at("optimized").at("nodes") == 11 && unavailable.at("copies_propagated") == 3,
          "recording and compilation diagnostic values are conflated");
    check(unavailable.at("table_components_folded") == 4 && unavailable.at("value_classes_specialized") == 2 &&
              unavailable.at("optimization_budget_fallbacks") == 1,
          "shared table optimization diagnostics changed");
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
    compiled.preparation.expansion_sources = recorded.expansion_sources;
    compiled.preparation.expanded.nodes = 19;
    compiled.preparation.finalization_validation_ms = 2.;
    compiled.preparation.optimizations.private_writes_removed = 3;
    compiled.preparation.optimizations.regional_expressions_reused = 2;
    compiled.preparation.optimizations.expression_nodes_added = 1;
    compiled.preparation.iterations = 2;
    compiled.preparation.exit_reason = runes::ir::PipelineExitReason::converged;
    compiled.preparation.optimization_passes.push_back({.name = "structured-dataflow",
                                                        .iteration = 1,
                                                        .elapsed_ms = .5,
                                                        .before = {.nodes = 19},
                                                        .after = {.nodes = 11},
                                                        .changed = true,
                                                        .budget_exhausted = true,
                                                        .exit_reason = runes::ir::PassExitReason::budget_exhausted,
                                                        .constants_folded = 4});
    compiled.preparation.optimizations.fallbacks.push_back({"fact-budget", 1});
    const auto phases = sowilo::kernel_diagnostics(recorded, compiled);
    check(phases.at("expanded").at("nodes") == 19 && phases.at("finalization_expanded_validation_cpu_ms") == 2. &&
              phases.at("compile_input_validation_cpu_ms") == 6. &&
              phases.at("optimization_passes").at(0).at("constants_folded") == 4 &&
              phases.at("optimization_fallbacks").at(0).at("reason") == "fact-budget",
          "lazy finalization and input validation timing or pass diagnostics were conflated");
    check(phases.at("private_writes_removed") == 3 && phases.at("regional_expressions_reused") == 2 &&
              phases.at("expression_nodes_added") == 1,
          "structured pass counters were lost");
    check(phases.at("optimization_iterations") == 2 && phases.at("optimization_exit_reason") == "converged" &&
              phases.at("optimization_passes").at(0).at("changed") == true &&
              phases.at("optimization_passes").at(0).at("budget_exhausted") == true &&
              phases.at("optimization_passes").at(0).at("exit_reason") == "budget-exhausted",
          "pass or fixed-point exit diagnostics changed");

    check(unavailable.at("backend_compile_stages").at("cpu_selected_vector_width").is_null() &&
              unavailable.at("backend_compile_stages").at("cpu_effective_vector_width").is_null(),
          "unreported CPU widths must remain null");
    compiled.cpu_selected_vector_width = 16;
    compiled.cpu_effective_vector_width = 1;
    const auto widths = sowilo::kernel_diagnostics(recorded, compiled).at("backend_compile_stages");
    check(widths.at("cpu_selected_vector_width") == 16 && widths.at("cpu_effective_vector_width") == 1,
          "selected packet width and scalar fallback must remain distinct");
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
    compiled.preparation.expanded.nodes = 19;
    compiled.preparation.expansion_sources = recorded.expansion_sources;
    compiled.preparation.expansion_sources[0].invocations = 1;
    compiled.preparation.expansion_ms = 2.;
    const auto lazy = sowilo::kernel_diagnostics(recorded, compiled);
    check(lazy.at("expanded").at("nodes") == 19 && lazy.at("expansion_sources").at(0).at("invocations") == 1 &&
              lazy.at("expansion_cpu_ms") == 2.,
          "compile-time expansion must take precedence over optional generic inspection");
}
} // namespace

int main() {
    try {
        runtime_record_tests();
        configuration_tests();
        diagnostics_tests();
        std::cout << "render record contracts passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
