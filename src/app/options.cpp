#include "app/options.hpp"
#include "core/path.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace sowilo {
namespace {
template <typename T, std::size_t N>
T parse_choice(std::string_view text, const std::array<Choice<T>, N> &choices, const char *error) {
    for (const auto &choice : choices)
        if (choice.name == text) return choice.value;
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
    Option{"--cpu-cache", "DIR", "CPU native object cache (disabled by default)", 1, true},
    Option{"--size", "W H", "Override scene size (fallback: 256 256)", 2},
    Option{"--spp", "N", "Samples per pixel (64)", 1},
    Option{"--depth", "N", "Max scattering events (4; 0..1024)", 1},
    Option{"--film", "FORMAT", "ppm (default), pfm, exr or png", 1},
    Option{"--tone", "NAME", "standard (default) or reinhard", 1},
    Option{"--path", "DIR", "Output directory (out/NAME)", 1},
    Option{"--preview", "", "Show a native preview window", 0},
    Option{"--time", "", "Show detailed timings", 0},
    Option{"--seed", "N", "Unsigned 64-bit sampler seed (0)", 1, true},
    Option{"--sampler", "NAME", "independent (default) or sobol", 1, true},
    Option{"--light-sampler", "NAME", "power (default), uniform or bvh", 1, true},
    Option{"--mnee", "", "Sample specular caustics with manifold next-event estimation", 0, true},
    Option{"--manifold-method", "METHOD", "Enable manifold sampling: mnee or sms", 1, true},
    Option{"--sms-trial-batch", "N", "Inverse-probability trials per dispatch (4; 1..64)", 1, true},
    Option{"--manifold-statistics", "", "Record SMS solve, root and ray execution counts", 0, true},
    Option{"--manifold-seed-points", "N", "Surface seed points per caster (16; 1..4096)", 1, true},
    Option{"--transmittance", "NAME", "rrt (default), dt, rt, rdt, rm-*, ps-*, urm or urm-biased", 1, true},
    Option{"--ray-steps", "N", "Ray-marching samples across heterogeneous support (16)", 1, true},
    Option{"--series-order", "NAME", "Single-term order: poisson (default) or geometric", 1, true},
    Option{"--volume-sampling", "NAME", "collision (default) or functional distance sampling", 1, true},
    Option{"--volume-direct-sampling", "NAME",
           "collision (default), distance-equiangular-mis or auto (currently collision; MIS/auto require unbiased T)",
           1, true},
    Option{"--volume-direction-guide", "NAME", "phase (default) or lighting-cache direction proposal", 1, true},
    Option{"--volume-statistics", "", "Record volume coefficient queries and traversal intervals", 0, true},
    Option{"--volume-guide-rate", "N", "Functional guide Poisson rate multiplier (1)", 1, true},
    Option{"--volume-guide", "NAME", "Functional guide: rrt (default) or estimator", 1, true},
    Option{"--volume-quadrature", "N", "Functional scattering nodes per piece (1)", 1, true},
    Option{"--volume-control", "NAME", "constant, trilinear-continuous or trilinear-discontinuous", 1, true},
    Option{"--volume-control-resolution", "N", "Super-grid cells/axis, power of two from 1 to 128", 1, true},
    Option{"--volume-control-grid", "bounds|voxel8", "Bounds-fitted grid or voxel-aligned 8^3 cells", 1, true},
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
float exposure(std::string_view text) {
    float value{};
    const auto r = std::from_chars(text.data(), text.data() + text.size(), value);
    const double scale = std::exp2(static_cast<double>(value));
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size() || !std::isfinite(value) || !std::isfinite(scale) ||
        scale == 0.)
        throw std::invalid_argument("--exposure requires finite stops producing a finite positive scale");
    return value;
}
} // namespace
CliOptions parse_cli(std::span<const std::string_view> args) {
    CliOptions cli;
    if (args.empty()) {
        cli.command = Command::Help;
        return cli;
    }
    auto &o = cli.render;
    bool enabled = true, scene = false, render_option = false;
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
            auto path = [&]() {
                const auto value = take();
                if (value.empty()) throw std::invalid_argument(std::string(arg) + " requires a non-empty path/name");
                return std::filesystem::path(value);
            };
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
            } else if (arg == "--cpu-cache") {
                o.cpu_cache = path();
            } else {
                render_option = true;
                if (arg == "--size") {
                    o.width = integer(take(), arg);
                    o.height = integer(take(), arg);
                    o.size_set = true;
                } else if (arg == "--spp") {
                    o.spp = integer(take(), arg);
                    o.specified |= cli_spp;
                } else if (arg == "--depth") {
                    o.depth = integer(take(), arg, true);
                    o.specified |= cli_depth;
                } else if (arg == "--seed") {
                    o.seed = integer<std::uint64_t>(take(), arg, true);
                    o.specified |= cli_seed;
                } else if (arg == "--mnee") {
                    o.mnee = true;
                    o.specified |= cli_mnee;
                } else if (arg == "--manifold-method") {
                    o.manifold_method =
                        parse_choice(take(), manifold_method_choices, "--manifold-method must be mnee or sms");
                    o.mnee = true;
                    o.specified |= cli_manifold_method | cli_mnee;
                } else if (arg == "--manifold-statistics") {
                    o.manifold_statistics = true;
                    o.specified |= cli_manifold_statistics;
                } else if (arg == "--sms-trial-batch") {
                    o.sms_trial_batch = integer(take(), arg);
                    if (o.sms_trial_batch > 64u) throw std::invalid_argument("--sms-trial-batch must be in 1..64");
                    o.specified |= cli_sms_trial_batch;
                } else if (arg == "--manifold-seed-points") {
                    o.manifold_seed_points = integer(take(), arg);
                    if (o.manifold_seed_points > 4096u)
                        throw std::invalid_argument("--manifold-seed-points must be in 1..4096");
                    o.specified |= cli_manifold_seed_points;
                } else if (arg == "--transmittance") {
                    o.transmittance = parse_choice(take(), transmittance_choices, "unknown transmittance estimator");
                    o.specified |= cli_transmittance;
                } else if (arg == "--ray-steps") {
                    o.ray_marching_steps = integer(take(), arg);
                    o.specified |= cli_ray_steps;
                } else if (arg == "--series-order") {
                    o.series_order =
                        parse_choice(take(), series_order_choices, "--series-order must be poisson or geometric");
                    o.specified |= cli_series_order;
                } else if (arg == "--volume-sampling") {
                    o.volume_sampling = parse_choice(take(), volume_sampling_choices,
                                                     "--volume-sampling must be functional or collision");
                    o.specified |= cli_volume_sampling;
                } else if (arg == "--volume-direct-sampling") {
                    o.volume_direct_sampling =
                        parse_choice(take(), volume_direct_sampling_choices,
                                     "--volume-direct-sampling must be collision, distance-equiangular-mis or auto");
                    o.specified |= cli_volume_direct;
                } else if (arg == "--volume-direction-guide") {
                    o.volume_direction_guide = parse_choice(take(), volume_direction_guide_choices,
                                                            "--volume-direction-guide must be phase or lighting-cache");
                    o.specified |= cli_volume_guide;
                } else if (arg == "--volume-statistics") {
                    o.volume_statistics = true;
                    o.specified |= cli_volume_statistics;
                } else if (arg == "--volume-guide-rate") {
                    o.functional.guide_rate = integer(take(), arg);
                    o.specified |= cli_guide_rate;
                } else if (arg == "--volume-guide") {
                    o.functional.guide =
                        parse_choice(take(), functional_guide_choices, "--volume-guide must be rrt or estimator");
                    o.specified |= cli_functional_guide;
                } else if (arg == "--volume-quadrature") {
                    o.functional.quadrature_samples = integer(take(), arg);
                    o.specified |= cli_quadrature;
                } else if (arg == "--volume-control") {
                    o.volume_control.kind = parse_choice(take(), volume_control_choices, "unknown volume control");
                    o.specified |= cli_volume_control;
                } else if (arg == "--volume-control-resolution") {
                    const auto value = integer(take(), arg);
                    if (value > 128 || (value & (value - 1)))
                        throw std::invalid_argument("control resolution must be a power of two from 1 to 128");
                    o.volume_control.resolution = value;
                    o.specified |= cli_volume_control_resolution;
                } else if (arg == "--volume-control-grid") {
                    o.volume_control.grid = parse_choice(take(), volume_control_grid_choices,
                                                         "--volume-control-grid must be bounds or voxel8");
                    o.specified |= cli_volume_control_grid;
                } else if (arg == "--sampler") {
                    o.sampler = parse_choice(take(), sampler_choices, "--sampler must be independent or sobol");
                    o.specified |= cli_sampler;
                } else if (arg == "--light-sampler") {
                    o.light_sampler =
                        parse_choice(take(), light_sampler_choices, "--light-sampler must be power, uniform, or bvh");
                    o.specified |= cli_light_sampler;
                } else if (arg == "--aov") {
                    auto values = take();
                    for (;;) {
                        const auto comma = values.find(',');
                        const auto value = values.substr(0, comma);
                        bool found = false;
                        for (unsigned n = 0; n < aov_names.size(); ++n)
                            if (value == aov_names[n]) {
                                o.aovs |= 1u << n;
                                found = true;
                            }
                        if (!found)
                            throw std::invalid_argument("--aov accepts shadow, ng, ns, ns-raw separated by commas");
                        o.specified |= cli_aov;
                        if (comma == std::string_view::npos) break;
                        values.remove_prefix(comma + 1);
                    }
                } else if (arg == "--out") {
                    o.output_name = path();
                    o.specified |= cli_out;
                } else if (arg == "--path") {
                    o.output_directory = path();
                    o.specified |= cli_path;
                } else if (arg == "--log")
                    o.log = path();
                else if (arg == "--exposure") {
                    o.tone.exposure_ev = exposure(take());
                    o.specified |= cli_exposure;
                } else if (arg == "--tone") {
                    const auto value = take();
                    if (value == "standard")
                        o.tone.mapping = ToneMapping::Standard;
                    else if (value == "reinhard")
                        o.tone.mapping = ToneMapping::Reinhard;
                    else
                        throw std::invalid_argument("--tone must be standard or reinhard");
                    o.specified |= cli_tone;
                } else if (arg == "--preview")
                    o.preview = true;
                else if (arg == "--time")
                    o.show_timing = true;
                else if (arg == "--film") {
                    const auto value = take();
                    if (value == "ppm")
                        o.film = FilmFormat::Ppm;
                    else if (value == "pfm")
                        o.film = FilmFormat::Pfm;
                    else if (value == "exr")
                        o.film = FilmFormat::Exr;
                    else if (value == "png")
                        o.film = FilmFormat::Png;
                    else
                        throw std::invalid_argument("--film must be ppm, pfm, exr, or png");
                    o.specified |= cli_film;
                }
            }
        } else {
            if (scene || arg.empty()) throw std::invalid_argument("specify exactly one non-empty JSON scene");
            o.scene = arg;
            scene = true;
        }
    }
    if (cli.command != Command::Render && render_option)
        throw std::invalid_argument("render options cannot be used with a diagnostic command");
    if (cli.command == Command::Render || cli.command == Command::Validate) {
        if (!scene) throw std::invalid_argument("a JSON scene is required");
    } else if (scene)
        throw std::invalid_argument("this diagnostic command does not accept a scene");
    const auto pixels = static_cast<std::uint64_t>(o.width) * o.height;
    if (pixels > std::numeric_limits<std::uint32_t>::max() || o.width > std::numeric_limits<int>::max() / 3 ||
        o.height > std::numeric_limits<int>::max())
        throw std::invalid_argument("image dimensions exceed pixel or encoder limits");
    if (o.depth > 1024) throw std::invalid_argument("--depth must not exceed 1024");
    if (o.volume_control.grid == VolumeControlGrid::Voxel8 && o.volume_control.resolution)
        throw std::invalid_argument("voxel8 fixes cell size; omit --volume-control-resolution");
    validate_volume_direct_sampling(o.volume_direct_sampling, o.volume_sampling, o.transmittance);
    validate_volume_direction_guide(o.volume_direction_guide);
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
        out << "  " << std::left << std::setw(column) << label_of(o) << o.description << '\n';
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
