#include "scene/scene.hpp"
#include "app/film_output.hpp"
#include "core/path.hpp"
#include <optional>
#include <stdexcept>
#include <string>

namespace sowilo {
namespace {
void validate_output_paths(const std::vector<std::filesystem::path> &files, const std::filesystem::path &scene) {
    for (std::size_t i = 0; i < files.size(); ++i) {
        if (paths_alias(files[i], scene))
            throw std::invalid_argument("output/log must not overwrite the scene: " + utf8_path(files[i]));
        for (std::size_t j = 0; j < i; ++j)
            if (paths_alias(files[i], files[j]) || file_is_parent(files[i], files[j]) ||
                file_is_parent(files[j], files[i]))
                throw std::invalid_argument("conflicting output/log paths: " + utf8_path(files[i]));
    }
}
OutputPlan resolve_output(const RenderOptions &o, const std::filesystem::path &default_log) {
    auto name = o.output_name.value_or(o.scene.stem());
    if (!is_file_name(name)) throw std::invalid_argument("cannot derive a safe output name");
    std::filesystem::path directory;
    if (o.output_directory) {
        if (o.output_directory->empty()) throw std::invalid_argument("--path requires a directory");
        directory = o.output_directory->lexically_normal();
        auto tail = directory.filename();
        if (tail.empty()) tail = directory.parent_path().filename();
        if (!o.output_name && is_file_name(tail)) name = tail;
    } else
        directory = std::filesystem::path("out") / name;
    const auto suffix = [&](const std::string &ext) {
        auto file = directory / name;
        file += ext;
        return file;
    };
    OutputPlan plan{suffix("." + std::string(film_name(o.film))), suffix(".json"), o.log.value_or(default_log)};
    if (plan.log.empty() || plan.log.filename().empty() || plan.log.filename() == "." || plan.log.filename() == "..")
        throw std::invalid_argument("--log must name a file");
    std::vector files{plan.beauty, plan.record, plan.log};
    for (const auto &aov : aov_choices)
        if (o.aovs & aov_bit(aov.value)) {
            auto file = suffix("_" + std::string(aov.name) + "." + std::string(film_name(o.film)));
            plan.aovs.push_back({aov.value, file});
            files.push_back(file);
        }
    validate_output_paths(files, o.scene);
    return plan;
}
[[nodiscard]] std::optional<FilmFormat> film_format_from_extension(const std::filesystem::path &path) {
    auto extension = ascii_lowercase(path.extension().string());
    if (!extension.empty() && extension.front() == '.') extension.erase(extension.begin());
    return film_format_from_name(extension);
}
} // namespace
void adopt_scene_render(RenderOptions &o, const HostScene &scene) {
    const auto keep = [&](std::uint32_t bit) { return (o.specified & bit) == 0; };
    if (keep(cli_integrator)) o.integrator = scene.settings.integrator;
    if (keep(cli_mnee)) o.mnee = o.integrator == IntegratorKind::Path && scene.settings.mnee;
    if (o.integrator == IntegratorKind::Sppm) {
        if (o.mnee || !keep(cli_mnee_controls))
            throw std::invalid_argument("MNEE options require integrator path");
        if (keep(cli_photons)) o.photons_per_iteration = scene.settings.photons_per_iteration;
        if (keep(cli_initial_radius)) o.initial_radius = scene.settings.initial_radius;
        if (keep(cli_sppm_alpha)) o.sppm_alpha = scene.settings.sppm_alpha;
    } else if (!keep(cli_sppm_settings))
        throw std::invalid_argument(
            "--photons-per-iteration, --initial-radius and --sppm-alpha require integrator sppm");
    if (!o.size_set && scene.film.resolution) {
        o.width = (*scene.film.resolution)[0];
        o.height = (*scene.film.resolution)[1];
    }
    if (keep(cli_spp)) o.spp = scene.spp;
    if (keep(cli_depth)) o.depth = scene.settings.depth;
    o.color_mode = effective_color_mode(o, scene.settings);
    if (keep(cli_seed)) o.seed = scene.settings.seed;
    if (keep(cli_sampler)) o.sampler = scene.settings.sampler;
    if (keep(cli_light_sampler)) o.light_sampler = scene.settings.light_sampler;
    if (keep(cli_transmittance)) o.transmittance = scene.settings.transmittance;
    if (keep(cli_volume_statistics)) o.volume_statistics = scene.settings.volume_statistics;
    o.volume_multiple_scattering = scene.settings.volume_multiple_scattering;
    if (keep(cli_exposure)) o.tone.exposure_ev = scene.display.exposure_ev;
    if (keep(cli_tone)) o.tone.mapping = scene.display.mapping;
    if (keep(cli_aov)) o.aovs = scene.aovs;
    if (!scene.output_file || !keep(cli_film)) return;
    const auto format = film_format_from_extension(*scene.output_file);
    if (!format) throw std::invalid_argument("film file must end in ppm, pfm, exr, or png");
    o.film = *format;
}
OutputPlan plan_render_output(const RenderOptions &options, const HostScene &scene,
                              const std::filesystem::path &default_log) {
    RenderOptions planned = options;
    if (scene.output_file && (options.specified & (cli_path | cli_out)) == 0) {
        planned.output_name = scene.output_file->stem();
        const auto directory = scene.output_file->parent_path();
        planned.output_directory = directory.empty() ? std::filesystem::path(".") : directory;
    }
    return resolve_output(planned, default_log);
}
} // namespace sowilo
