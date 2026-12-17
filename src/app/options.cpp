#include "app/options.hpp"
#include "core/path.hpp"
#include "film/response.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace sowilo {
namespace {
template <typename T, std::size_t N>
T parse_choice(std::string_view text, const std::array<Choice<T>, N> &choices, const char *error) {
    if (const auto value = choice_from_name(text, choices)) return *value;
    throw std::invalid_argument(error);
}

struct Option {
    std::string_view name, values, description;
    unsigned arity;
    bool advanced{};
};
constexpr std::array options{
    Option{"--backend", "NAME", "auto (default), vulkan, metal or cpu", 1},
    Option{"--cpu-threads", "N", "CPU worker threads (0: automatic)", 1, true},
    Option{"--size", "W H", "Override scene size (fallback: 256 256)", 2},
    Option{"--integrator", "NAME", "path (default) or sppm", 1},
    Option{"--spp", "N", "Samples per pixel or SPPM iterations (64)", 1},
    Option{"--depth", "N", "Max scattering events", 1},
    Option{"--color-mode", "NAME", "rgb (default) or spectral", 1},
    Option{"--film", "FORMAT", "ppm (default), pfm, exr or png", 1},
    Option{"--tone", "NAME", "standard (default) or reinhard", 1},
    Option{"--path", "DIR", "Output directory (out/NAME)", 1},
    Option{"--preview", "", "Show a native preview window", 0},
    Option{"--time", "", "Show detailed timings", 0},
    Option{"--photons-per-iteration", "N", "SPPM photon paths per iteration (width x height)", 1, true},
    Option{"--initial-radius", "R", "SPPM search radius in metres (0.5% of scene diagonal)", 1, true},
    Option{"--sppm-alpha", "A", "SPPM radius update parameter in (0, 1) (2/3)", 1, true},
    Option{"--seed", "N", "Unsigned 64-bit sampler seed (0)", 1, true},
    Option{"--sampler", "NAME", "independent (default) or sobol", 1, true},
    Option{"--light-sampler", "NAME", "power (default), uniform or bvh", 1, true},
    Option{"--transmittance", "NAME", "rrt (default), dt or rt", 1, true},
    Option{"--mnee", "", "Connect lights through marked smooth casters", 0},
    Option{"--no-mnee", "", "Disable manifold connections", 0, true},
    Option{"--mnee-statistics", "", "Record manifold solver and continuation counters", 0, true},
    Option{"--mnee-trial-batch", "N", "Inverse probability trials per dispatch (4)", 1, true},
    Option{"--volume-statistics", "", "Record volume coefficient queries and traversal intervals", 0, true},
    Option{"--exposure", "EV", "Beauty display exposure in stops (0)", 1, true},
    Option{"--aov", "LIST", "shadow,ng,ns,ns-raw; repeats merge", 1, true},
    Option{"--out", "NAME", "Output base name (no directories)", 1, true},
    Option{"--log", "FILE", "Log file (PROJECT/render.log)", 1, true},
    Option{"--validate", "", "Validate scene without rendering", 0, true},
    Option{"--device-info", "", "Query selected backend without rendering", 0, true},
    Option{"--version", "", "Show build versions", 0, true},
    Option{"--help", "", "Show common options", 0},
    Option{"--help-all", "", "Show all options and output details", 0}};
template <typename T = std::uint32_t> T integer(std::string_view text, std::string_view option, bool zero = false) {
    T value{};
    const auto r = std::from_chars(text.data(), text.data() + text.size(), value);
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size() || (!zero && !value))
        throw std::invalid_argument(std::string(option) + " requires " +
                                    (zero ? "an unsigned integer" : "a positive unsigned integer") + " within " +
                                    std::to_string(sizeof(T) * 8) + " bits");
    return value;
}
float positive_scalar(std::string_view text, std::string_view option) {
    float value{};
    const auto r = std::from_chars(text.data(), text.data() + text.size(), value);
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size() || !std::isfinite(value) || value <= 0.f)
        throw std::invalid_argument(std::string(option) + " requires a finite positive number");
    return value;
}
float exposure(std::string_view text) {
    float value{};
    const auto r = std::from_chars(text.data(), text.data() + text.size(), value);
    const double scale = std::exp2(static_cast<double>(value));
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size() || !std::isfinite(value) || !std::isfinite(scale) ||
        scale == 0.)
        throw std::invalid_argument("--exposure requires finite stops producing a finite positive scale");
    return value;
}
std::filesystem::path require_path(std::string_view option, std::string_view value) {
    if (value.empty()) throw std::invalid_argument(std::string(option) + " requires a non-empty path/name");
    return std::filesystem::path(value);
}
void apply_aov_list(RenderOptions &options, std::string_view values) {
    for (;;) {
        const auto comma = values.find(',');
        const auto token = values.substr(0, comma);
        const auto aov = aov_from_name(token);
        if (!aov) throw std::invalid_argument("--aov accepts shadow, ng, ns, ns-raw separated by commas");
        options.aovs |= aov_bit(*aov);
        options.specified |= cli_aov;
        if (comma == std::string_view::npos) break;
        values.remove_prefix(comma + 1);
    }
}
void apply_render_option(RenderOptions &o, std::string_view arg, std::span<const std::string_view> args,
                         std::size_t &index) {
    auto take = [&] { return args[++index]; };
    if (arg == "--size") {
        o.width = integer(take(), arg);
        o.height = integer(take(), arg);
        o.size_set = true;
    } else if (arg == "--integrator") {
        o.integrator = parse_choice(take(), integrator_choices, "--integrator must be path or sppm");
        o.specified |= cli_integrator;
    } else if (arg == "--photons-per-iteration") {
        o.photons_per_iteration = integer(take(), arg);
        o.specified |= cli_photons;
    } else if (arg == "--initial-radius") {
        o.initial_radius = positive_scalar(take(), arg);
        o.specified |= cli_initial_radius;
    } else if (arg == "--sppm-alpha") {
        o.sppm_alpha = positive_scalar(take(), arg);
        if (o.sppm_alpha >= 1.f) throw std::invalid_argument("--sppm-alpha must be in (0, 1)");
        o.specified |= cli_sppm_alpha;
    } else if (arg == "--spp") {
        o.spp = integer(take(), arg);
        o.specified |= cli_spp;
    } else if (arg == "--depth") {
        o.depth = integer(take(), arg, true);
        o.specified |= cli_depth;
    } else if (arg == "--color-mode") {
        o.color_mode = parse_choice(take(), color_mode_choices, "--color-mode must be rgb or spectral");
        o.specified |= cli_color_mode;
    } else if (arg == "--seed") {
        o.seed = integer<std::uint64_t>(take(), arg, true);
        o.specified |= cli_seed;
    } else if (arg == "--transmittance") {
        o.transmittance = parse_choice(take(), transmittance_choices, "--transmittance must be dt, rt or rrt");
        o.specified |= cli_transmittance;
    } else if (arg == "--mnee" || arg == "--no-mnee") {
        o.mnee = arg == "--mnee";
        o.specified |= cli_mnee;
    } else if (arg == "--mnee-statistics") {
        o.mnee_statistics = true;
        o.specified |= cli_mnee_controls;
    } else if (arg == "--mnee-trial-batch") {
        o.mnee_trial_batch = integer(take(), arg);
        o.specified |= cli_mnee_controls;
    } else if (arg == "--volume-statistics") {
        o.volume_statistics = true;
        o.specified |= cli_volume_statistics;
    } else if (arg == "--sampler") {
        o.sampler = parse_choice(take(), sampler_choices, "--sampler must be independent or sobol");
        o.specified |= cli_sampler;
    } else if (arg == "--light-sampler") {
        o.light_sampler = parse_choice(take(), light_sampler_choices, "--light-sampler must be power, uniform, or bvh");
        o.specified |= cli_light_sampler;
    } else if (arg == "--aov") {
        apply_aov_list(o, take());
    } else if (arg == "--out") {
        o.output_name = require_path(arg, take());
        o.specified |= cli_out;
    } else if (arg == "--path") {
        o.output_directory = require_path(arg, take());
        o.specified |= cli_path;
    } else if (arg == "--log")
        o.log = require_path(arg, take());
    else if (arg == "--exposure") {
        o.tone.exposure_ev = exposure(take());
        o.specified |= cli_exposure;
    } else if (arg == "--tone") {
        o.tone.mapping = parse_choice(take(), tone_mapping_choices, "--tone must be standard or reinhard");
        o.specified |= cli_tone;
    } else if (arg == "--preview")
        o.preview = true;
    else if (arg == "--time")
        o.show_timing = true;
    else if (arg == "--film") {
        o.film = parse_choice(take(), film_format_choices, "--film must be ppm, pfm, exr, or png");
        o.specified |= cli_film;
    } else
        throw std::logic_error("unhandled option " + std::string(arg));
}
} // namespace
CliOptions parse_cli(std::span<const std::string_view> args) {
    CliOptions cli;
    if (args.empty()) {
        cli.command = Command::Help;
        return cli;
    }
    auto &o = cli.render;
    bool enabled = true, scene = false;
    auto command = [&](Command c) {
        if (cli.command != Command::Render && cli.command != c)
            throw std::invalid_argument("conflicting diagnostic commands");
        cli.command = c;
    };
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto arg = args[i];
        if (enabled && arg == "--") {
            enabled = false;
            continue;
        }
        if (enabled && arg.starts_with('-')) {
            const Option *spec = nullptr;
            for (const auto &entry : options)
                if (entry.name == arg) {
                    spec = &entry;
                    break;
                }
            if (arg == "--batch-spp" || arg.starts_with("--batch-spp="))
                throw std::invalid_argument("--batch-spp was removed; delete it to use automatic scheduling");
            if (!spec) throw std::invalid_argument("unknown option: " + std::string(arg));
            if (arg == "--help" || arg == "--help-all") {
                cli.command = arg == "--help-all" ? Command::HelpAll : Command::Help;
                return cli;
            }
            for (unsigned n = 1; n <= spec->arity; ++n)
                if (i + n >= args.size() || args[i + n].starts_with("--"))
                    throw std::invalid_argument("missing value for " + std::string(arg));
            auto take = [&]() { return args[++i]; };
            if (arg == "--version")
                command(Command::Version);
            else if (arg == "--validate")
                command(Command::Validate);
            else if (arg == "--device-info")
                command(Command::DeviceInfo);
            else if (arg == "--backend") {
                o.backend = take();
                if (o.backend != "auto" && o.backend != "vulkan" && o.backend != "metal" && o.backend != "cpu")
                    throw std::invalid_argument("--backend must be auto, vulkan, metal or cpu");
            } else if (arg == "--cpu-threads") {
                o.cpu_threads = integer(take(), arg, true);
            } else {
                apply_render_option(o, arg, args, i);
            }
        } else {
            if (scene || arg.empty()) throw std::invalid_argument("specify exactly one non-empty JSON scene");
            o.scene = arg;
            scene = true;
        }
    }
    const auto permitted = cli.command == Command::Validate ? cli_color_mode | cli_integrator | cli_sppm_settings | cli_mnee : 0u;
    if (cli.command != Command::Render &&
        ((o.specified & ~permitted) || o.size_set || o.log || o.show_timing || o.preview))
        throw std::invalid_argument("render options cannot be used with a diagnostic command");
    if (cli.command == Command::Render || cli.command == Command::Validate) {
        if (!scene) throw std::invalid_argument("a JSON scene is required");
    } else if (scene)
        throw std::invalid_argument("this diagnostic command does not accept a scene");
    if (!within_pixel_index_limits(o.width, o.height) || !within_image_encoder_limits(o.width, o.height))
        throw std::invalid_argument("image dimensions exceed pixel or encoder limits");
    try {
        validate_configured_path_depth(o.depth);
    } catch (const std::invalid_argument &error) {
        throw std::invalid_argument("--depth " + std::string(error.what()));
    }

    if (o.output_name && !is_file_name(*o.output_name))
        throw std::invalid_argument("--out requires a file name without directories; use --path DIR --out NAME");
    return cli;
}
RenderOptions parse_render_options(std::span<const std::string_view> args) {
    auto cli = parse_cli(args);
    if (cli.command != Command::Render) throw std::invalid_argument("expected a render command");
    return cli.render;
}
std::string render_usage(bool all) {
    std::ostringstream out;
    out << "Sowilo - path tracer built with Runes\n"
           "Usage: sowilo [options] scene.json\n\n"
           "  sowilo scenes/cornell_box/scene.json --spp 256 --film exr\n\n"
           "Options (defaults in parentheses):\n";
    const auto label_of = [](const Option &o) {
        auto label = std::string(o.name);
        if (!o.values.empty()) label += " " + std::string(o.values);
        return label;
    };
    std::size_t width = 2;
    for (const auto &o : options) width = std::max(width, label_of(o).size());
    const auto column = static_cast<int>(width + 2);
    const auto print = [&](const Option &o) {
        out << "  " << std::left << std::setw(column) << label_of(o) << o.description;
        if (o.name == "--depth") out << " (" << default_path_depth << "; 0.." << max_path_depth << ')';
        out << '\n';
    };
    for (const auto &o : options)
        if (!o.advanced) print(o);
    if (all) {
        out << "\nSampling, output and diagnostics:\n";
        for (const auto &o : options)
            if (o.advanced) print(o);
        out << "  " << std::left << std::setw(column) << "--"
            << "End option parsing\n"
               "\nOutput:\n"
               "  Writes NAME.FORMAT and NAME.json inside --path DIR (default: out/NAME).\n"
               "  NAME defaults to DIR's last component, or the scene stem without --path.\n"
               "  For '.' or a root directory, NAME falls back to the scene stem.\n"
               "  --out NAME overrides the name; extensions are always appended.\n"
               "  Example: --path results --out test --film exr writes results/test.exr\n"
               "  and results/test.json.\n"
               "  PNG, PPM and preview share --tone and --exposure. Standard clips\n"
               "  highlights; --tone reinhard restores the previous tone mapping.\n"
               "  EXR/PFM linear output and diagnostic AOVs bypass display settings.\n"
               "\nOptions can precede or follow the scene; repeated scalars use the last value.\n"
               "Progress and ETA are on; SOWILO_NO_PROGRESS=1 hides them.\n"
               "Close preview or press Escape to save completed samples.\n";
    } else {
        out << "\nWrites an image + JSON record to out/NAME/ by default.\n";
    }
    out << "Ctrl+C saves completed samples.\n";
    return out.str();
}
} // namespace sowilo
