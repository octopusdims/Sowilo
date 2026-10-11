#include "app/film_output.hpp"
#include "core/path.hpp"
#include <cctype>
#include <cwctype>
#include <stdexcept>
#include <string>
#include <system_error>

namespace sowilo {
namespace {
bool alias(const std::filesystem::path &a, const std::filesystem::path &b) {
    auto normalize = [](const std::filesystem::path &path) {
        std::error_code error;
        auto result = std::filesystem::weakly_canonical(std::filesystem::absolute(path), error);
        if (error) result = std::filesystem::absolute(path).lexically_normal();
#ifdef _WIN32
        auto text = result.native();
        for (auto &c : text) c = static_cast<wchar_t>(std::towlower(c));
        result = text;
#endif
        return result;
    };
    if (normalize(a) == normalize(b)) return true;
    std::error_code ec;
    return std::filesystem::equivalent(a, b, ec) && !ec;
}
bool file_is_parent(const std::filesystem::path &file, const std::filesystem::path &child) {
    auto parent = std::filesystem::absolute(child).parent_path();
    while (!parent.empty()) {
        if (alias(file, parent)) return true;
        const auto next = parent.parent_path();
        if (next == parent) break;
        parent = next;
    }
    return false;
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
    auto suffix = [&](std::string ext) {
        auto file = directory / name;
        file += ext;
        return file;
    };
    OutputPlan plan{suffix("." + std::string(film_name(o.film))), suffix(".json"), o.log.value_or(default_log)};
    if (plan.log.empty() || plan.log.filename().empty() || plan.log.filename() == "." || plan.log.filename() == "..")
        throw std::invalid_argument("--log must name a file");
    std::vector files{plan.beauty, plan.record, plan.log};
    for (unsigned i = 0; i < aov_names.size(); ++i)
        if (o.aovs & (1u << i)) {
            auto file = suffix("_" + std::string(aov_names[i]) + "." + std::string(film_name(o.film)));
            plan.aovs.push_back({static_cast<Aov>(i), file});
            files.push_back(file);
        }
    for (std::size_t i = 0; i < files.size(); ++i) {
        if (alias(files[i], o.scene))
            throw std::invalid_argument("output/log must not overwrite the scene: " + files[i].string());
        for (std::size_t j = 0; j < i; ++j)
            if (alias(files[i], files[j]) || file_is_parent(files[i], files[j]) || file_is_parent(files[j], files[i]))
                throw std::invalid_argument("conflicting output/log paths: " + files[i].string());
    }
    return plan;
}
} // namespace
void adopt_scene_render(RenderOptions &o, const HostScene &scene) {
    const auto keep = [&](std::uint32_t bit) { return (o.specified & bit) == 0; };
    if (keep(cli_spp)) o.spp = scene.spp;
    if (keep(cli_depth)) o.depth = scene.settings.depth;
    if (keep(cli_seed)) o.seed = scene.settings.seed;
    if (keep(cli_sampler)) o.sampler = scene.settings.sampler;
    if (keep(cli_light_sampler)) o.light_sampler = scene.settings.light_sampler;
    if (keep(cli_mnee)) o.mnee = scene.settings.mnee;
    if (keep(cli_manifold_method)) o.manifold_method = scene.settings.manifold_method;
    if (keep(cli_sms_trial_batch)) o.sms_trial_batch = scene.settings.sms_trial_batch;
    if (keep(cli_manifold_statistics)) o.manifold_statistics = scene.settings.manifold_statistics;
    if (keep(cli_manifold_seed_points)) o.manifold_seed_points = scene.settings.manifold_seed_points;
    if (keep(cli_transmittance)) o.transmittance = scene.settings.transmittance;
    if (keep(cli_ray_steps)) o.ray_marching_steps = scene.settings.ray_marching_steps;
    if (keep(cli_series_order)) o.series_order = scene.settings.series_order;
    if (keep(cli_volume_sampling)) o.volume_sampling = scene.settings.volume_sampling;
    if (keep(cli_volume_direct)) o.volume_direct_sampling = scene.settings.volume_direct_sampling;
    if (keep(cli_volume_guide)) o.volume_direction_guide = scene.settings.volume_direction_guide;
    if (keep(cli_volume_statistics)) o.volume_statistics = scene.settings.volume_statistics;
    if (keep(cli_guide_rate)) o.functional.guide_rate = scene.settings.functional.guide_rate;
    if (keep(cli_functional_guide)) o.functional.guide = scene.settings.functional.guide;
    if (keep(cli_quadrature)) o.functional.quadrature_samples = scene.settings.functional.quadrature_samples;
    if (keep(cli_volume_control)) o.volume_control.kind = scene.settings.volume_control.kind;
    if (keep(cli_volume_control_resolution)) o.volume_control.resolution = scene.settings.volume_control.resolution;
    if (keep(cli_volume_control_grid)) o.volume_control.grid = scene.settings.volume_control.grid;
    if (keep(cli_exposure)) o.tone.exposure_ev = scene.display.exposure_ev;
    if (keep(cli_tone)) o.tone.mapping = scene.display.mapping;
    if (keep(cli_aov)) o.aovs = scene.aovs;
    if (!scene.output_file || !keep(cli_film)) return;
    auto extension = scene.output_file->extension().string();
    for (auto &character : extension)
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    if (extension == ".ppm")
        o.film = FilmFormat::Ppm;
    else if (extension == ".pfm")
        o.film = FilmFormat::Pfm;
    else if (extension == ".exr")
        o.film = FilmFormat::Exr;
    else if (extension == ".png")
        o.film = FilmFormat::Png;
    else
        throw std::invalid_argument("film file must end in ppm, pfm, exr, or png");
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
