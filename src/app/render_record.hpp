#pragma once
#include "app/render_options.hpp"
#include "app/film_output.hpp"
#include <nlohmann/json_fwd.hpp>

namespace runes::ir {
struct PreparationDiagnostics;
struct CompilationDiagnostics;
} // namespace runes::ir

namespace sowilo {
struct HostScene;
struct BatchStatistics;
class StartupMetrics;
[[nodiscard]] nlohmann::json startup_diagnostics(const StartupMetrics &);
[[nodiscard]] nlohmann::json render_submission_record(const BatchStatistics &);
// Serialization uses CPU data and diagnostic values, without creating a device.
[[nodiscard]] nlohmann::json render_configuration(const RenderOptions &, const HostScene &, const OutputPlan &);
[[nodiscard]] nlohmann::json render_output_manifest(const OutputPlan &);
[[nodiscard]] nlohmann::json kernel_diagnostics(const runes::ir::PreparationDiagnostics &,
                                                const runes::ir::CompilationDiagnostics &);
} // namespace sowilo
