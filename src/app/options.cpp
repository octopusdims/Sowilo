#include "app/options.hpp"
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <cwctype>

namespace sowilo {
namespace {
struct Option {
    std::string_view name, values, description;
    unsigned arity;
    bool advanced{};
};
constexpr std::array options{
    Option{"--backend", "NAME", "auto (default), vulkan or metal", 1},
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
    Option{"--mnee", "", "Sample refractive caustics with manifold next-event estimation", 0, true},
    Option{"--transmittance", "NAME", "rrt (default), dt, rt, rdt, rm-*, ps-*, urm or urm-biased", 1, true},
    Option{"--ray-steps", "N", "Ray-marching samples across heterogeneous support (16)", 1, true},
    Option{"--series-order", "NAME", "Single-term order: poisson (default) or geometric", 1, true},
    Option{"--volume-sampling", "NAME", "collision (default) or functional distance sampling", 1, true},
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
    Option{"--validate-numerics", "", "Reject numerical failures before saving", 0, true},
    Option{"--device-info", "", "Query selected backend without rendering", 0, true},
    Option{"--version", "", "Show build versions", 0, true},
    Option{"--help", "", "Show common options", 0},
    Option{"--help-all", "", "Show all options and output details", 0}
};
template<typename T = std::uint32_t> T integer(std::string_view text, std::string_view option, bool zero = false) {
    T value{};
    const auto r = std::from_chars(text.data(), text.data() + text.size(), value);
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size() || (!zero && !value))
        throw std::invalid_argument(std::string(option) + " requires " + (zero ? "an unsigned integer" : "a positive unsigned integer") + " within " + std::to_string(sizeof(T) * 8) + " bits");
    return value;
}
float exposure(std::string_view text) {
    float value{};
    const auto r = std::from_chars(text.data(), text.data() + text.size(), value);
    const double scale = std::exp2(static_cast<double>(value));
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size() || !std::isfinite(value) ||
        !std::isfinite(scale) || scale == 0.) throw std::invalid_argument("--exposure requires finite stops producing a finite positive scale");
    return value;
}
bool safe_name(const std::filesystem::path &p) {
    return !p.empty() && !p.has_root_path() && !p.has_parent_path() && !p.filename().empty() && p != "." && p != "..";
}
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
        if (alias(file,parent)) return true;
        const auto next = parent.parent_path();
        if (next == parent) break;
        parent = next;
    }
    return false;
}
} // namespace
std::string_view film_name(FilmFormat format) {
    switch (format) {
        case FilmFormat::Ppm: return "ppm"; case FilmFormat::Pfm: return "pfm";
        case FilmFormat::Exr: return "exr"; case FilmFormat::Png: return "png";
    }
    throw std::invalid_argument("invalid film format");
}
CliOptions parse_cli(std::span<const std::string_view> args) {
    CliOptions cli;
    if (args.empty()) { cli.command = Command::Help; return cli; }
    auto &o = cli.render;
    bool enabled = true, scene = false, render_option = false;
    auto command = [&](Command c) {
        if (cli.command != Command::Render && cli.command != c) throw std::invalid_argument("conflicting diagnostic commands");
        cli.command = c;
    };
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto arg = args[i];
        if (enabled && arg == "--") { enabled = false; continue; }
        if (enabled && arg.starts_with('-')) {
            const Option *spec = nullptr;
            for (const auto &entry : options) if (entry.name == arg) { spec = &entry; break; }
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
            if (arg == "--version") command(Command::Version);
            else if (arg == "--validate") command(Command::Validate);
            else if (arg == "--device-info") command(Command::DeviceInfo);
            else if (arg == "--backend") {
                o.backend = take();
                if (o.backend != "auto" && o.backend != "vulkan" && o.backend != "metal")
                    throw std::invalid_argument("--backend must be auto, vulkan or metal");
            } else {
                render_option = true;
                if (arg == "--size") { o.width = integer(take(), arg); o.height = integer(take(), arg); o.size_set = true; }
                else if (arg == "--spp") o.spp = integer(take(), arg);
                else if (arg == "--depth") o.depth = integer(take(), arg, true);
                else if (arg == "--seed") o.seed = integer<std::uint64_t>(take(), arg, true);
                else if (arg == "--mnee") o.mnee = true;
                else if (arg == "--transmittance") {
                    const auto value = take();
                    if (value == "rrt") o.transmittance = TransmittanceKind::ResidualRatio;
                    else if (value == "rdt") o.transmittance = TransmittanceKind::ResidualDelta;
                    else if (value == "rt") o.transmittance = TransmittanceKind::Ratio;
                    else if (value == "dt") o.transmittance = TransmittanceKind::Delta;
                    else if (value == "rm-midpoint") o.transmittance = TransmittanceKind::RayMarchingMidpoint;
                    else if (value == "rm-jittered") o.transmittance = TransmittanceKind::RayMarchingJittered;
                    else if (value == "ps-single") o.transmittance = TransmittanceKind::PowerSeriesSingle;
                    else if (value == "ps-truncated") o.transmittance = TransmittanceKind::PowerSeriesTruncated;
                    else if (value == "ps-recursive") o.transmittance = TransmittanceKind::PowerSeriesRecursive;
                    else if (value == "ps-cmf") o.transmittance = TransmittanceKind::PowerSeriesCmf;
                    else if (value == "ps-cmf-majorant") o.transmittance = TransmittanceKind::PowerSeriesCmfMajorant;
                    else if (value == "urm") o.transmittance = TransmittanceKind::UnbiasedRayMarching;
                    else if (value == "urm-biased") o.transmittance = TransmittanceKind::BiasedRayMarching;
                    else throw std::invalid_argument("unknown transmittance estimator");
                }
                else if (arg == "--ray-steps") o.ray_marching_steps=integer(take(),arg);
                else if (arg == "--series-order") {
                    const auto value=take();
                    if (value=="poisson") o.series_order=SeriesOrderDistribution::Poisson;
                    else if (value=="geometric") o.series_order=SeriesOrderDistribution::Geometric;
                    else throw std::invalid_argument("--series-order must be poisson or geometric");
                }
                else if (arg == "--volume-sampling") {
                    const auto value=take();
                    if (value=="functional") o.volume_sampling=VolumeSamplingKind::Functional;
                    else if (value=="collision") o.volume_sampling=VolumeSamplingKind::Collision;
                    else throw std::invalid_argument("--volume-sampling must be functional or collision");
                }
                else if (arg == "--volume-statistics") o.volume_statistics=true;
                else if (arg == "--volume-guide-rate") o.functional.guide_rate=integer(take(),arg);
                else if (arg == "--volume-guide") {
                    const auto value=take();
                    if (value=="rrt") o.functional.guide=FunctionalGuideKind::Rrt;
                    else if (value=="estimator") o.functional.guide=FunctionalGuideKind::Estimator;
                    else throw std::invalid_argument("--volume-guide must be rrt or estimator");
                }
                else if (arg == "--volume-quadrature") o.functional.quadrature_samples=integer(take(),arg);
                else if (arg == "--volume-control") {
                    const auto value=take();
                    if (value=="constant") o.volume_control.kind=VolumeControlKind::Constant;
                    else if (value=="trilinear-continuous") o.volume_control.kind=VolumeControlKind::TrilinearContinuous;
                    else if (value=="trilinear-discontinuous") o.volume_control.kind=VolumeControlKind::TrilinearDiscontinuous;
                    else throw std::invalid_argument("unknown volume control");
                }
                else if (arg == "--volume-control-resolution") {
                    const auto value=integer(take(),arg);
                    if (value>128 || (value&(value-1))) throw std::invalid_argument("control resolution must be a power of two from 1 to 128");
                    o.volume_control.resolution=value;
                }
                else if (arg == "--volume-control-grid") {
                    const auto value=take();
                    if (value=="bounds") o.volume_control.grid=VolumeControlGrid::Bounds;
                    else if (value=="voxel8") o.volume_control.grid=VolumeControlGrid::Voxel8;
                    else throw std::invalid_argument("--volume-control-grid must be bounds or voxel8");
                }
                else if (arg == "--sampler") {
                    const auto value = take();
                    if (value == "independent") o.sampler = SamplerKind::Independent;
                    else if (value == "sobol") o.sampler = SamplerKind::Sobol;
                    else throw std::invalid_argument("--sampler must be independent or sobol");
                }
                else if (arg == "--light-sampler") {
                    const auto value = take();
                    if (value == "power") o.light_sampler = LightSamplerKind::Power;
                    else if (value == "uniform") o.light_sampler = LightSamplerKind::Uniform;
                    else if (value == "bvh") o.light_sampler = LightSamplerKind::Bvh;
                    else throw std::invalid_argument("--light-sampler must be power, uniform, or bvh");
                }
                else if (arg == "--aov") {
                    auto values = take();
                    for (;;) {
                        const auto comma = values.find(',');
                        const auto value = values.substr(0, comma);
                        bool found = false;
                        for (unsigned n = 0; n < aov_names.size(); ++n) if (value == aov_names[n]) {
                            o.aovs |= 1u << n; found = true;
                        }
                        if (!found) throw std::invalid_argument("--aov accepts shadow, ng, ns, ns-raw separated by commas");
                        if (comma == std::string_view::npos) break;
                        values.remove_prefix(comma + 1);
                    }
                }
                else if (arg == "--out") o.output_name = path();
                else if (arg == "--path") o.output_directory = path();
                else if (arg == "--log") o.log = path();
                else if (arg == "--exposure") o.tone.exposure_ev = exposure(take());
                else if (arg == "--tone") {
                    const auto value = take();
                    if (value == "standard") o.tone.mapping = ToneMapping::Standard;
                    else if (value == "reinhard") o.tone.mapping = ToneMapping::Reinhard;
                    else throw std::invalid_argument("--tone must be standard or reinhard");
                }
                else if (arg == "--preview") o.preview = true;
                else if (arg == "--time") o.show_timing = true;
                else if (arg == "--validate-numerics") o.validate_numerics = true;
                else if (arg == "--film") {
                    const auto value = take();
                    if (value == "ppm") o.film = FilmFormat::Ppm;
                    else if (value == "pfm") o.film = FilmFormat::Pfm;
                    else if (value == "exr") o.film = FilmFormat::Exr;
                    else if (value == "png") o.film = FilmFormat::Png;
                    else throw std::invalid_argument("--film must be ppm, pfm, exr, or png");
                }
            }
        } else {
            if (scene || arg.empty()) throw std::invalid_argument("specify exactly one non-empty JSON scene");
            o.scene = arg; scene = true;
        }
    }
    if (cli.command != Command::Render && render_option) throw std::invalid_argument("render options cannot be used with a diagnostic command");
    if (cli.command == Command::Render || cli.command == Command::Validate) {
        if (!scene) throw std::invalid_argument("a JSON scene is required");
    } else if (scene) throw std::invalid_argument("this diagnostic command does not accept a scene");
    const auto pixels = static_cast<std::uint64_t>(o.width) * o.height;
    if (pixels > std::numeric_limits<std::uint32_t>::max() || o.width > std::numeric_limits<int>::max() / 3 ||
        o.height > std::numeric_limits<int>::max()) throw std::invalid_argument("image dimensions exceed pixel or encoder limits");
    if (o.depth > 1024) throw std::invalid_argument("--depth must not exceed 1024");
    if (o.volume_control.grid==VolumeControlGrid::Voxel8 && o.volume_control.resolution)
        throw std::invalid_argument("voxel8 fixes cell size; omit --volume-control-resolution");
    if (o.output_name && !safe_name(*o.output_name)) throw std::invalid_argument("--out requires a file name without directories; use --path DIR --out NAME");
    return cli;
}
RenderOptions parse_render_options(std::span<const std::string_view> args) {
    auto cli = parse_cli(args);
    if (cli.command != Command::Render) throw std::invalid_argument("expected a render command");
    return cli.render;
}
OutputPlan plan_outputs(const RenderOptions &o, const std::filesystem::path &default_log) {
    auto name = o.output_name.value_or(o.scene.stem());
    if (!safe_name(name)) throw std::invalid_argument("cannot derive a safe output name");
    std::filesystem::path directory;
    if (o.output_directory) {
        if (o.output_directory->empty()) throw std::invalid_argument("--path requires a directory");
        directory = o.output_directory->lexically_normal();
        auto tail = directory.filename();
        if (tail.empty()) tail = directory.parent_path().filename();
        if (!o.output_name && safe_name(tail)) name = tail;
    } else directory = std::filesystem::path("out") / name;
    auto suffix = [&](std::string ext) { auto file = directory / name; file += ext; return file; };
    OutputPlan plan{suffix("." + std::string(film_name(o.film))), suffix(".json"), o.log.value_or(default_log)};
    if (plan.log.empty() || plan.log.filename().empty() || plan.log.filename() == "." || plan.log.filename() == "..")
        throw std::invalid_argument("--log must name a file");
    std::vector files{plan.beauty, plan.record, plan.log};
    for (unsigned i = 0; i < aov_names.size(); ++i) if (o.aovs & (1u << i)) {
        auto file = suffix("_" + std::string(aov_names[i]) + "." + std::string(film_name(o.film)));
        plan.aovs.push_back({static_cast<Aov>(i),file}); files.push_back(file);
    }
    for (std::size_t i = 0; i < files.size(); ++i) {
        if (alias(files[i], o.scene)) throw std::invalid_argument("output/log must not overwrite the scene: " + files[i].string());
        for (std::size_t j = 0; j < i; ++j)
            if (alias(files[i], files[j]) || file_is_parent(files[i],files[j]) || file_is_parent(files[j],files[i]))
                throw std::invalid_argument("conflicting output/log paths: " + files[i].string());
    }
    return plan;
}
std::string render_usage(bool all) {
    std::ostringstream out;
    out << "Sowilo - path tracer built with Runes\n"
           "Usage: sowilo [options] scene.json\n\n"
           "  sowilo scenes/cornell_box/scene.json --spp 256 --film exr\n\n"
           "Options (defaults in parentheses):\n";
    const auto print = [&](const Option &o) {
        auto label = std::string(o.name);
        if (!o.values.empty()) label += " " + std::string(o.values);
        out << "  " << std::left << std::setw(23) << label << o.description << '\n';
    };
    for (const auto &o : options) if (!o.advanced) print(o);
    if (all) {
        out << "\nSampling, output and diagnostics:\n";
        for (const auto &o : options) if (o.advanced) print(o);
        out << "  " << std::left << std::setw(23) << "--" << "End option parsing\n"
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
