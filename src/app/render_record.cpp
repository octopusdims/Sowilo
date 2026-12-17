#include "app/render_record.hpp"
#include <runes/runtime/diagnostics.hpp>
#include "app/render_loop.hpp"
#include "core/path.hpp"
#include "core/spectral_curve.hpp"
#include "core/spectral_resources.hpp"
#include "core/startup_metrics.hpp"
#include "scene/scene.hpp"
#include "renderer/path_renderer.hpp"
#include <runes/ir/passes/pipeline.hpp>
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>

namespace sowilo {
using Json = nlohmann::json;
Json startup_diagnostics(const StartupMetrics &startup) {
    const auto metrics = startup.snapshot();
    return Json{
        {"cpu_operation_ms", metrics.cpu_ms},
        {"gpu_submission_ms", metrics.gpu_ms},
        {"counts", metrics.counts},
        {"scope", "aggregated operations overlap with parent stages and GPU work; do not sum into total wall time"}};
}
Json render_submission_record(const BatchStatistics &batch) {
    return Json{{"first_sample", batch.first_sample},
                {"sample_count", batch.sample_count},
                {"completed_spp", batch.completed_spp},
                {"cpu_ms", batch.cpu_ms},
                {"submit_cpu_ms", batch.submit_cpu_ms},
                {"dispatch_count", batch.dispatch_count},
                {"dependency_count", batch.dependency_count},
                {"gpu_ms", batch.gpu_ms ? Json(*batch.gpu_ms) : Json(nullptr)},
                {"elapsed_ms", batch.elapsed_ms}};
}
Json render_configuration(const RenderOptions &o, const HostScene &host, const OutputPlan &plan) {
    Json configuration{{"scene", utf8_path(std::filesystem::absolute(o.scene))},
                       {"width", o.width},
                       {"height", o.height},
                       {"requested_spp", o.spp},
                       {"integrator", integrator_name(o.integrator)},
                       {"depth", o.depth},
                       {"color_mode", color_mode_name(o.color_mode)},
                       {"seed", o.seed},
                       {"exposure_ev", o.tone.exposure_ev},
                       {"tone_mapping", tone_mapping_name(o.tone.mapping)},
                       {"backend", o.backend},
                       {"preview", o.preview},
                       {"film", film_name(o.film)},
                       {"sampler", sampler_name(o.sampler)},
                       {"light_sampler", light_sampler_name(o.light_sampler)},
                       {"transmittance", transmittance_name(o.transmittance)},
                       {"volume_multiple_scattering", o.volume_multiple_scattering}};
    configuration["mnee"] = o.mnee;
    if (o.mnee) configuration["mnee_trial_batch"] = o.mnee_trial_batch;
    if (o.color_mode == ColorMode::Spectral)
        configuration["spectral"] = {{"wavelength_range_nm", {spectral_lambda_min_nm, spectral_lambda_max_nm}},
                                     {"wavelength_sampler", "uniform"},
                                     {"rgb_reconstruction", spectral_rgb_table_version}};
    if (o.integrator == IntegratorKind::Sppm)
        configuration["sppm"] = {
            {"photons_per_iteration", o.photons_per_iteration ? o.photons_per_iteration : o.width * o.height},
            {"initial_radius", o.initial_radius ? Json(o.initial_radius) : Json(nullptr)},
            {"sppm_alpha", o.sppm_alpha}};
    configuration["cpu"] = {{"requested_threads", o.cpu_threads}};
    configuration["scene_film"] = {
        {"iso", host.film.iso}, {"white_balance", host.film.white_balance}, {"max_component", nullptr}};
    if (std::isfinite(host.film.max_component)) configuration["scene_film"]["max_component"] = host.film.max_component;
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
        {"velocity", {host.camera.velocity[0], host.camera.velocity[1], host.camera.velocity[2]}}};
    if (host.camera.clipping_range)
        configuration["camera"]["clipping_range_m"] = *host.camera.clipping_range;
    const bool progressive = o.integrator == IntegratorKind::Sppm;
    configuration["scheduling"] = {{"mode", progressive ? "iteration" : "automatic"},
                                   {"first_spp", 1},
                                   {"max_spp", progressive ? 1u : AutoBatchPolicy::max_samples},
                                   {"poll_ms", RenderLoop::poll_interval.count()},
                                   {"preview_hz", RenderLoop::preview_hz},
                                   {"progress_ms", RenderLoop::progress_interval.count()}};
    if (!progressive)
        configuration["scheduling"].update({{"target_ms", render_batch_budget(o.preview)},
                                            {"smoothing", AutoBatchPolicy::smoothing},
                                            {"max_growth", 2}});
    configuration["aov"] = Json::array();
    for (const auto &aov : plan.aovs) {
        const auto name = aov_name(aov.kind);
        configuration["aov"].push_back(name);
    }
    return configuration;
}

Json render_output_manifest(const OutputPlan &plan) {
    Json output_manifest{{"beauty", utf8_path(plan.beauty)}, {"record", utf8_path(plan.record)}};
    for (const auto &aov : plan.aovs) {
        const auto name = aov_name(aov.kind);
        output_manifest[std::string(name)] = utf8_path(aov.path);
    }
    return output_manifest;
}

Json kernel_diagnostics(const runes::PreparationDiagnostics &record, const runes::CompilationDiagnostics &compile) {
    const auto &prepared = compile.preparation;
    const auto &expanded = prepared.expansion_sources.empty() ? record : prepared;
    auto metrics = [](const runes::ir::StageMetrics &m) {
        return Json{{"functions", m.functions},
                    {"nodes", m.nodes},
                    {"blocks", m.blocks},
                    {"statements", m.statements},
                    {"parameters", m.parameters},
                    {"locals", m.locals},
                    {"private_array_declarations", m.private_allocations},
                    {"private_array_declared_bytes", m.private_bytes},
                    {"shared_array_declarations", m.shared_allocations},
                    {"shared_array_declared_bytes", m.shared_bytes}};
    };
    Json regions = Json::array();
    for (const auto &region : prepared.recording_regions)
        regions.push_back({{"name", region.name}, {"nodes", region.nodes}, {"cpu_ms", region.elapsed_ms}});
    Json sources = Json::array();
    for (const auto &source : expanded.expansion_sources) {
        Json calls = Json::array();
        for (const auto &call : source.decisions)
            calls.push_back({{"file", call.location.file}, {"line", call.location.line},
                             {"operations", call.operations}, {"retained", call.retained}, {"reason", call.reason}});
        sources.push_back({{"function", source.function},
                           {"recorded_hash", source.recorded_hash},
                           {"calls", std::move(calls)},
                           {"invocations", source.invocations},
                           {"nodes", source.nodes},
                           {"statements", source.statements},
                           {"private_array_declarations", source.private_allocations},
                           {"file", source.call_site.file},
                           {"line", source.call_site.line}});
    }
    const auto &optimized = prepared.optimizations;
    Json passes = Json::array(), fallbacks = Json::array();
    for (const auto &pass : prepared.optimization_passes)
        passes.push_back({{"name", pass.name},
                          {"iteration", pass.iteration},
                          {"cpu_ms", pass.elapsed_ms},
                          {"before", metrics(pass.before)},
                          {"after", metrics(pass.after)},
                          {"changed", pass.changed},
                          {"budget_exhausted", pass.budget_exhausted},
                          {"exit_reason", runes::ir::to_string(pass.exit_reason)},
                          {"constants_folded", pass.constants_folded},
                          {"branches_removed", pass.branches_removed},
                          {"dead_nodes_removed", pass.dead_nodes_removed},
                          {"dead_statements_removed", pass.dead_statements_removed},
                          {"expressions_reused", pass.expressions_reused},
                          {"private_reads_forwarded", pass.private_reads_forwarded},
                          {"private_writes_removed", pass.private_writes_removed},
                          {"regional_expressions_reused", pass.regional_expressions_reused},
                          {"immutable_reads_reused", pass.immutable_reads_reused}});
    for (const auto &fallback : optimized.fallbacks)
        fallbacks.push_back({{"reason", fallback.reason}, {"count", fallback.count}});
    return {
        {"optimization_enabled", prepared.optimization_enabled},
        {"optimization_iterations", prepared.iterations},
        {"optimization_exit_reason", runes::ir::to_string(prepared.exit_reason)},
        {"recorded", metrics(record.recorded)},
        {"expanded", metrics(expanded.expanded)},
        {"optimized", metrics(prepared.optimized)},
        {"recording_regions", regions},
        {"expansion_sources", sources},
        {"optimization_passes", passes},
        {"optimization_fallbacks", fallbacks},
        {"constants_folded", optimized.constants_folded},
        {"copy_candidates", optimized.copy_candidates},
        {"copies_propagated", optimized.copies_propagated},
        {"constant_branches_removed", optimized.branches_removed},
        {"dead_nodes_removed", optimized.dead_nodes_removed},
        {"expressions_reused", optimized.expressions_reused},
        {"table_components_folded", optimized.table_components_folded},
        {"value_classes_specialized", optimized.value_classes_specialized},
        {"immutable_fact_bytes", optimized.fact_bytes},
        {"optimization_budget_fallbacks", optimized.budget_fallbacks},
        {"dataflow_iterations", optimized.dataflow_iterations},
        {"private_reads_forwarded", optimized.private_reads_forwarded},
        {"private_writes_removed", optimized.private_writes_removed},
        {"regional_expressions_reused", optimized.regional_expressions_reused},
        {"expression_nodes_added", optimized.expression_nodes_added},
        {"expression_statements_added", optimized.expression_statements_added},
        {"immutable_reads_reused", optimized.immutable_reads_reused},
        {"specialization_nodes_added", optimized.specialization_nodes_added},
        {"specialization_statements_added", optimized.specialization_statements_added},
        {"program_cache_hit", compile.program_cache_hit ? Json(*compile.program_cache_hit) : Json(nullptr)},
        {"program_cache_lookup_cpu_ms", compile.program_cache_lookup_ms ? Json(*compile.program_cache_lookup_ms) : Json(nullptr)},
        {"recording_cpu_ms", record.recording_ms},
        {"record_validation_cpu_ms", record.record_validation_ms},
        {"expansion_cpu_ms", expanded.expansion_ms},
        {"finalization_expanded_validation_cpu_ms", expanded.finalization_validation_ms},
        {"compile_input_validation_cpu_ms", prepared.expanded_validation_ms},
        {"optimization_cpu_ms", prepared.optimization_ms},
        {"optimized_validation_cpu_ms", prepared.optimized_validation_ms},
        {"backend_lowering_and_compile_cpu_ms", compile.backend_lowering_ms},
        {"backend_compile_stages",
         {{"spirv_codegen_and_validation_cpu_ms",
           compile.spirv_codegen_and_validation_ms ? Json(*compile.spirv_codegen_and_validation_ms) : Json(nullptr)},
          {"native_pipeline_creation_cpu_ms",
           compile.native_pipeline_creation_ms ? Json(*compile.native_pipeline_creation_ms) : Json(nullptr)},
          {"specialization_cache_hit",
           compile.specialization_cache_hit ? Json(*compile.specialization_cache_hit) : Json(nullptr)},
          {"cpu_selected_vector_width",
           compile.cpu_selected_vector_width ? Json(*compile.cpu_selected_vector_width) : Json(nullptr)},
          {"cpu_effective_vector_width",
           compile.cpu_effective_vector_width ? Json(*compile.cpu_effective_vector_width) : Json(nullptr)},
          {"llvm_lowering_cpu_ms", compile.llvm_lowering_ms ? Json(*compile.llvm_lowering_ms) : Json(nullptr)},
          {"cpu_object_cache_lookup_ms",
           compile.cpu_object_cache_lookup_ms ? Json(*compile.cpu_object_cache_lookup_ms) : Json(nullptr)},
          {"llvm_optimization_cpu_ms",
           compile.llvm_optimization_ms ? Json(*compile.llvm_optimization_ms) : Json(nullptr)},
          {"native_codegen_and_link_cpu_ms",
           compile.native_codegen_and_link_ms ? Json(*compile.native_codegen_and_link_ms) : Json(nullptr)},
          {"cpu_object_cache_hit", compile.cpu_object_cache_hit ? Json(*compile.cpu_object_cache_hit) : Json(nullptr)},
          {"scope",
           "Per-request backend stages. Vulkan: SPIR-V generation/validation and synchronous pipeline creation. CPU: LLVM lowering, optimization, native codegen/link and verified object-cache reuse. Unexecuted or unreported stages are null; the parent includes additional setup and cache work."}}},
        {"backend_cache_lookup_reported", compile.backend_cache_lookup},
        {"backend_cache_hit", compile.backend_cache_hit},
        {"artifact_bytes", compile.artifact_bytes ? Json(*compile.artifact_bytes) : Json(nullptr)},
        {"spirv_local_storage",
         {{"supported", compile.local_storage.supported},
          {"enabled", compile.local_storage.enabled},
          {"control_flow_fallback", compile.local_storage.control_flow_fallback},
          {"eligible", compile.local_storage.eligible},
          {"lowered", compile.local_storage.lowered},
          {"retained", compile.local_storage.retained},
          {"mutable_locals", compile.local_storage.mutable_locals},
          {"function_variables", compile.local_storage.function_variables},
          {"scope",
           "Lowered IR local bindings and emitted SPIR-V Function variables (including arrays and effect-result storage); not registers, spills or bytes"}}},
        {"storage_scope", "IR array declarations; not measured registers, spills or device memory"}};
}
} // namespace sowilo
