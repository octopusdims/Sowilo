#include "app/render_record.hpp"
#include "app/render_session.hpp"
#include "app/volume_metadata.hpp"
#include "core/path.hpp"
#include "scene/scene.hpp"
#include "integrator/mega_path.hpp"
#include <runes/ir/pipeline.hpp>
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>

namespace sowilo {
using Json = nlohmann::json;
Json manifold_statistics_record(const SmsStatistics &s) {
    const auto &e = s.execution;
    const auto solves = double(e[8]) + double(e[9]) + double(e[10]) + double(e[11]);
    return {{"dispatches", s.dispatches},
            {"inverse_resume_dispatches", s.inverse_resume_dispatches},
            {"queue_peak_bytes", s.queue_capacity_bytes},
            {"completed_inverse_jobs", s.session_inverse_jobs},
            {"completed_inverse_trials", s.session_inverse_trials},
            {"maximum_trials", s.session_maximum_trials},
            {"log2_trial_histogram", s.session_trial_histogram},
            {"mean_trials",
             s.session_inverse_jobs ? double(s.session_inverse_trials) / double(s.session_inverse_jobs) : 0.},
            {"last_batch_maximum_trials", s.maximum_trials},
            {"last_batch_log2_trial_histogram", s.inverse_trial_histogram},
            {"executed_ray_queries", e[0]},
            {"executed_solve_failures",
             {{"unspecified", e[1]},
              {"seed", e[2]},
              {"projection", e[3]},
              {"singular", e[4]},
              {"arithmetic", e[5]},
              {"iteration_limit", e[6]}}},
            {"executed_solve_successes", e[7]},
            {"solve_success_rate", solves ? Json(double(e[7]) / solves) : Json(nullptr)},
            {"root_match_rate", e[13] ? Json(double(e[12]) / double(e[13])) : Json(nullptr)},
            {"executed_solves_by_phase",
             {{"initial", e[8]}, {"sms_allocation", e[9]}, {"inverse", e[10]}, {"pt_allocation", e[11]}}},
            {"root_matches", e[12]},
            {"root_comparisons", e[13]},
            {"topology_rejections", e[14]},
            {"execution_scope",
             "All dispatched work including replay and cancellation; completed estimates exclude cancelled batches"}};
}
Json render_configuration(const RenderOptions &o, const HostScene &host, const OutputPlan &plan) {
    Json configuration{{"scene", utf8_path(std::filesystem::absolute(o.scene))},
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
                       {"manifold_method", manifold_method_name(o.manifold_method)},
                       {"sms_trial_batch", o.sms_trial_batch},
                       {"sms_allocation_probes",
                        {{"smooth", sms_smooth_allocation_probes}, {"rough_or_mapped", sms_rough_allocation_probes}}},
                       {"manifold_statistics", o.manifold_statistics},
                       {"manifold_seed_points", o.manifold_seed_points},
                       {"transmittance", transmittance_name(o.transmittance)},
                       {"volume_sampling", volume_sampling_name(o.volume_sampling)},
                       {"volume_direct_sampling", volume_direct_sampling_name(o.volume_direct_sampling)}};
    const auto requested_volume = volume_sampling_metadata(o.volume_direct_sampling, o.volume_direction_guide);
    configuration["cpu"] = {{"requested_threads", o.cpu_threads}, {"cache_directory", utf8_path(o.cpu_cache)}};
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
    configuration["camera"] = {{"type", camera_names.at(static_cast<unsigned>(host.camera.kind))},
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
    for (const auto &aov : plan.aovs) {
        const auto name = aov_names[static_cast<unsigned>(aov.kind)];
        configuration["aov"].push_back(name);
    }
    return configuration;
}

Json render_output_manifest(const OutputPlan &plan) {
    Json output_manifest{{"beauty", utf8_path(plan.beauty)}, {"record", utf8_path(plan.record)}};
    for (const auto &aov : plan.aovs) {
        const auto name = aov_names[static_cast<unsigned>(aov.kind)];
        output_manifest[std::string(name)] = utf8_path(aov.path);
    }
    return output_manifest;
}

Json kernel_diagnostics(const runes::ir::PreparationDiagnostics &record,
                        const runes::ir::CompilationDiagnostics &compile) {
    const auto &prepared = compile.preparation;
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
    Json sources = Json::array();
    for (const auto &source : record.expansion_sources)
        sources.push_back({{"function", source.function},
                           {"recorded_hash", source.recorded_hash},
                           {"invocations", source.invocations},
                           {"nodes", source.nodes},
                           {"statements", source.statements},
                           {"private_array_declarations", source.private_allocations},
                           {"file", source.call_site.file},
                           {"line", source.call_site.line}});
    const auto &optimized = prepared.optimizations;
    return {
        {"optimization_enabled", prepared.optimization_enabled},
        {"recorded", metrics(record.recorded)},
        {"expanded", metrics(record.expanded)},
        {"optimized", metrics(prepared.optimized)},
        {"expansion_sources", sources},
        {"constants_folded", optimized.constants_folded},
        {"copy_candidates", optimized.copy_candidates},
        {"copies_propagated", optimized.copies_propagated},
        {"constant_branches_removed", optimized.branches_removed},
        {"dead_nodes_removed", optimized.dead_nodes_removed},
        {"recording_cpu_ms", record.recording_ms},
        {"record_validation_cpu_ms", record.record_validation_ms},
        {"expansion_cpu_ms", record.expansion_ms},
        {"finalization_expanded_validation_cpu_ms", record.expanded_validation_ms},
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
