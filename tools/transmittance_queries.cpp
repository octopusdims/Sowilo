#include "app/device.hpp"
#include "volume/transmittance.hpp"
#include "volume/density_grid.hpp"
#include "volume/vdb/loaders.hpp"
#include "film/film.hpp"
#include <nanovdb/GridHandle.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

using namespace runes;
using namespace sowilo;
using Json = nlohmann::json;
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void save_json(const std::filesystem::path &path, const Json &value) {
    std::ofstream file(path);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << value.dump(2) << '\n';
}
struct Method {
    const char *name;
    TransmittanceKind estimator;
    gpu::volume::ResidualControl control;
};
constexpr Method methods[]{{"dt", TransmittanceKind::Delta, gpu::volume::ResidualControl::Paper},
                           {"rt", TransmittanceKind::Ratio, gpu::volume::ResidualControl::Paper},
                           {"rrt-min", TransmittanceKind::ResidualRatio, gpu::volume::ResidualControl::Minimum},
                           {"rrt-mean", TransmittanceKind::ResidualRatio, gpu::volume::ResidualControl::Average},
                           {"rrt-paper", TransmittanceKind::ResidualRatio, gpu::volume::ResidualControl::Paper}};
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 3 || argc > 10)
            throw std::runtime_error(
                "usage: sowilo_transmittance_queries GRID OUTPUT [WIDTH=192] [HEIGHT=192] [MAX_QUERIES_PER_PIXEL=64] [BACKEND=auto] [PEAK_OPTICAL_DEPTH=8] [CONTROL] [RESOLUTION]");
        const std::filesystem::path input = argv[1], output = argv[2];
        const unsigned width = argc > 3 ? std::stoul(argv[3]) : 192, height = argc > 4 ? std::stoul(argv[4]) : 192;
        const double budget = argc > 5 ? std::stod(argv[5]) : 64.;
        const double peak = argc > 7 ? std::stod(argv[7]) : 8.;
        VolumeControlSettings control;
        const bool control_experiment = argc > 8;
        if (control_experiment) {
            const std::string name = argv[8];
            if (name == "trilinear-continuous")
                control.kind = VolumeControlKind::TrilinearContinuous;
            else if (name == "trilinear-discontinuous")
                control.kind = VolumeControlKind::TrilinearDiscontinuous;
            else if (name != "constant")
                throw std::runtime_error("unknown control");
            if (argc > 9) control.resolution = std::stoul(argv[9]);
        }
        if (!width || !height || width > 4096 || height > 4096 || !(budget >= 16 && budget <= 1024) ||
            !(peak > 0 && peak <= 256))
            throw std::runtime_error("invalid dimensions or query budget");
        if (std::filesystem::exists(output)) throw std::runtime_error("output must be a new directory");
        Context context;
        register_native_backends(context);
        const auto backend = select_backend(context, argc > 6 ? argv[6] : "auto");
        auto device = check_gpu(create_backend_device(context, backend));
        const auto grid = input.extension() == ".nvdb" ? load_nvdb_density(input) : load_vdb_density(input);
        if (grid->empty()) throw std::runtime_error("benchmark needs a nonempty density grid");
        std::filesystem::create_directories(output);
        const unsigned pixels = width * height;
        const auto lo = grid->hierarchy.bounds.min, hi = grid->hierarchy.bounds.max;
        const auto extent = hi - lo;
        const float dz = length(transform_vector(grid->index_to_object, {0, 0, 1}));
        const auto direction = normalize(transform_vector(grid->index_to_object, {0, 0, 1}));
        const float limit = (extent.z + 2) * dz;
        const auto layers = unsigned(extent.z);
        if (float(layers) != extent.z || std::floor(lo.z) != lo.z)
            throw std::runtime_error("reference needs integer support bounds");
        // A fixed orthographic camera follows grid Z; fit the entire XY support
        // with 5% padding. Pixel centres are identical for every method/sample.
        const float ysize = 1.05f * std::max(extent.y, extent.x * height / width), xsize = ysize * width / height;
        std::vector<float3> origins;
        origins.reserve(pixels);
        std::vector<double> integrals;
        integrals.reserve(pixels);
        auto buffer = nanovdb::HostBuffer::create(grid->nano.words.size() * sizeof(std::uint32_t));
        std::memcpy(buffer.data(), grid->nano.words.data(), grid->nano.words.size() * sizeof(std::uint32_t));
        nanovdb::GridHandle<> native(std::move(buffer));
        auto reader = native.grid<float>()->getAccessor();
        for (unsigned py = 0; py < height; ++py)
            for (unsigned px = 0; px < width; ++px) {
                const float x = (lo.x + hi.x) * .5f + ((float(px) + .5f) / width - .5f) * xsize;
                const float y = (lo.y + hi.y) * .5f + (.5f - (float(py) + .5f) / height) * ysize;
                origins.push_back(to_runes(transform_point(grid->index_to_object, {x, y, lo.z - 1})));
                double integral = 0.;
                if (x >= lo.x && x <= hi.x && y >= lo.y && y <= hi.y) {
                    const int ix = int(std::floor(x)), iy = int(std::floor(y));
                    const double fx = double(x) - ix, fy = double(y) - iy;
                    // Independent double-precision reference using upstream NanoVDB.
                    // At fixed XY, density is linear between integer Z planes, so
                    // the trapezoidal integral on each unit interval is exact.
                    for (unsigned z = 0; z <= layers; ++z) {
                        double plane = 0.;
                        for (int a = 0; a < 2; ++a)
                            for (int b = 0; b < 2; ++b)
                                plane += reader.getValue({ix + a, iy + b, int(lo.z) + int(z)}) * (a ? fx : 1 - fx) *
                                         (b ? fy : 1 - fy);
                        integral += plane * ((z == 0 || z == layers) ? .5 : 1.);
                    }
                }
                integrals.push_back(integral * dz);
            }
        const auto rays = check_gpu(device.create_buffer<float3>(origins));
        auto image = device.create_buffer<float3>(pixels);
        auto counters = device.create_buffer<uint3>(pixels);
        auto batch = device.create_uniform(uint2{});
        Json manifest{{"device", device.name()},
                      {"backend", backend},
                      {"grid", std::filesystem::absolute(input).string()},
                      {"width", width},
                      {"height", height},
                      {"max_queries_per_pixel", budget},
                      {"peak_optical_depth", peak},
                      {"roulette", false},
                      {"reference", "CPU FP64 exact trilinear Z integral, upstream NanoVDB accessor"},
                      {"camera", "fixed pixel centres, orthographic along index Z, 5% XY support padding"},
                      {"density_bytes", grid->nano.words.size() * 4},
                      {"majorant_nodes", grid->hierarchy.majorants.size()},
                      {"results", Json::array()}};
        manifest["control"] = {{"kind", volume_control_name(control.kind)}, {"resolution", control.resolution}};
        for (bool colored : {false, true}) {
            const std::string color = colored ? "rgb" : "gray";
            const auto dir = output / color;
            std::filesystem::create_directory(dir);
            // Dataset-independent normalization: green peak-density optical
            // depth across the whole support is fixed; colored ratios are 1:4:8.
            const float scale = float(peak / (double(grid->hierarchy.majorants.front().maximum) * extent.z * dz));
            if (!(scale > 0.f) || !std::isfinite(scale * 2.f))
                throw std::runtime_error("normalized extinction is outside the FP32 coefficient range");
            const Vec3 sigma = colored ? Vec3{scale * .25f, scale, scale * 2} : Vec3{scale, scale, scale};
            const std::vector<Medium> media{
                {.name = "absorption", .kind = MediumKind::Grid, .sigma_a = sigma, .grid = grid}};
            const std::vector<Volume> regions{{.name = "grid", .medium_index = 0}};
            const auto preparation = Clock::now();
            const auto volumes = upload_compact_volumes(device, media, regions, nullptr, control);
            const double preparation_ms = elapsed(preparation);
            const auto metadata = check_gpu(volumes.runtime->tables.meta.download());
            const auto values = check_gpu(volumes.runtime->tables.values.download());
            const auto cell_storage = metadata[metadata[0][0] + 1u];
            // Account for the packed representation's actual topology/bounds and
            // control rows; do not report legacy descriptor buffer sizes.
            const auto majorant_bytes = std::uint64_t(cell_storage[1]) * (sizeof(uint4) + 3u * sizeof(float4));
            const auto control_bytes = std::uint64_t(cell_storage[1]) * 5u * sizeof(float4);
            unsigned leaf_channels = 0, capped_channels = 0;
            for (unsigned i = 0; !control_experiment && i < grid->hierarchy.majorants.size(); ++i)
                if (!grid->hierarchy.majorants[i].children) {
                    for (unsigned c = 0; c < 3; ++c) {
                        ++leaf_channels;
                        const double average = double(grid->hierarchy.majorants[i].average) * to_runes(sigma)[c];
                        if (values[metadata[cell_storage[0] + i][1] + 3u][c] < average * (1. - 1e-6)) ++capped_channels;
                    }
                }
            std::vector<Vec3> reference;
            reference.reserve(pixels);
            for (const double integral : integrals)
                reference.push_back({float(std::exp(-sigma.x * integral)), float(std::exp(-sigma.y * integral)),
                                     float(std::exp(-sigma.z * integral))});
            const Film exact(width, height, reference, 1);
            write_exr(dir / "reference.exr", exact);
            write_png(dir / "reference.png", exact);
            // Check the CPU reference against GPU midpoint quadrature on the
            // actual world-space rays. This also detects transform/reader drift.
            Kernel1D reference_kernel = [=](BufferWrite<float3> out) {
                using namespace sowilo::gpu;
                const auto id = dispatch_id().x;
                volume::RuntimeRayRegionGeometry ray(volume::TableRegion{volumes.runtime->tables, UInt{0u}},
                                                     rays->read(id), Float3{to_runes(direction)}, Float{limit});
                Var<float> integral = 0.f;
                for_(layers, [&](UInt z) {
                    integral.store(integral.load() + (ray.density((cast<float>(z) + 1.5f) * dz) * dz));
                });
                out.write(id, volume::exponential(Float3{to_runes(sigma)}, integral.load()));
            };
            const auto reference_pipeline = check_gpu(device.compile(reference_kernel));
            CommandEncoder ref_commands;
            check_gpu(ref_commands.dispatch(reference_pipeline(image), pixels));
            check_gpu(check_gpu(device.submit(std::move(ref_commands))).wait());
            double reference_error = 0.;
            const auto gpu_reference = check_gpu(image.download());
            for (unsigned i = 0; i < pixels; ++i)
                for (unsigned c = 0; c < 3; ++c)
                    reference_error =
                        std::max(reference_error, std::abs(double(gpu_reference[i][c]) - to_runes(reference[i])[c]));
            if (!(reference_error < 1e-4))
                throw std::runtime_error("CPU/GPU reference mismatch: " + std::to_string(reference_error));
            manifest[color] = {
                {"sigma", {sigma.x, sigma.y, sigma.z}},      {"cpu_gpu_reference_max_abs", reference_error},
                {"preparation_ms", preparation_ms},          {"representation", "runtime_tables"},
                {"majorant_bytes", majorant_bytes},          {"control_bytes", control_bytes},
                {"cell_bytes", volumes.runtime->cell_bytes}, {"gpu_bytes", volumes.runtime->gpu_bytes},
                {"leaf_control_channels", leaf_channels},    {"paper_control_below_average_channels", capped_channels}};
            if (control_experiment) {
                Kernel1D control_kernel = [=](BufferWrite<float3> out) {
                    using namespace sowilo::gpu;
                    volume::Walker walker(volumes, rays->read(dispatch_id().x), Float3{to_runes(direction)},
                                          Float{limit}, UInt{0u}, false, nullptr, true, volume::QueryRole::Extinction);
                    Var<float> t = 0.f;
                    Var<runes::float3> optical = float3{};
                    while_(
                        [&] { return t.load() < limit; },
                        [&] {
                            const auto segment = walker.interval(t.load(), Float{limit});
                            const auto polynomial = volume::control_polynomial(segment, volume::ResidualControl::Paper);
                            optical.store(optical.load() + (gpu::scale(polynomial.average(t.load(), segment.end.load()),
                                                                       segment.end.load() - t.load())));
                            t.store(segment.end.load());
                        });
                    out.write(dispatch_id().x, volume::exponential(optical.load(), Float{1.f}));
                };
                const auto pipeline = check_gpu(device.compile(control_kernel));
                CommandEncoder commands;
                check_gpu(commands.dispatch(pipeline(image), pixels));
                check_gpu(check_gpu(device.submit(std::move(commands))).wait());
                std::vector<Vec3> values;
                for (auto v : check_gpu(image.download())) values.push_back(from_runes(v));
                const Film film(width, height, std::move(values), 1);
                write_exr(dir / "control.exr", film);
                write_png(dir / "control.png", film);
            }
            for (const auto method : methods) {
                if (control_experiment && std::string_view(method.name) != "rrt-paper") continue;
                Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<uint3> stats, Uniform<uint2> parameters) {
                    using namespace sowilo::gpu;
                    const auto id = dispatch_id().x;
                    const auto parameters_value = parameters.value();
                    const auto spp = extract<0>(parameters_value), seed = extract<1>(parameters_value);
                    Var<std::uint32_t> invalid = 0u;
                    volume::TrackingStatistics queries;
                    volume::TransmittanceOptions options{
                        .control = method.control, .roulette = false, .statistics = &queries};
                    Var<runes::float3> sum = float3{};
                    for_(0u, spp, 1u, [&](UInt sample) {
                        const auto random =
                            sampling::pcg_hash(id ^ sampling::pcg_hash(sample ^ sampling::pcg_hash(seed)));
                        sum.store(sum.load() + (volume::transmittance(volumes, rays->read(id),
                                                                      Float3{to_runes(direction)}, Float{limit}, random,
                                                                      invalid, UInt{0u}, method.estimator, options)));
                    });
                    out.write(id, sum.load());
                    stats.write(
                        id, make_uint3(queries.extinction_queries.load(), queries.intervals.load(), invalid.load()));
                };
                const auto start = Clock::now();
                const auto pipeline = check_gpu(device.compile(kernel));
                const double compile_ms = elapsed(start);
                auto dispatch = [&](unsigned spp, unsigned seed) {
                    CommandEncoder commands;
                    check_gpu(commands.update(batch, uint2{spp, seed}));
                    check_gpu(commands.dispatch(pipeline(image, counters, batch), pixels));
                    const auto start = Clock::now();
                    check_gpu(check_gpu(device.submit(std::move(commands))).wait());
                    return elapsed(start);
                };
                auto counts = [&] {
                    std::array<std::uint64_t, 2> total{};
                    for (const auto v : check_gpu(counters.download())) {
                        if (v[2]) throw std::runtime_error("tracking majorant or numerical failure");
                        total[0] += v[0];
                        total[1] += v[1];
                    }
                    return total;
                };
                dispatch(32, 982451653u);
                const auto pilot = counts();
                const double qps = double(pilot[0]) / (32. * pixels);
                if (!(qps > 0)) throw std::runtime_error("zero-query pilot; needs a different cost metric");
                const auto targets = control_experiment ? std::vector<double>{budget}
                                                        : std::vector<double>{budget / 16, budget / 4, budget};
                const auto seeds = control_experiment ? std::vector<unsigned>{101, 211, 307, 401, 503, 601, 701, 809}
                                                      : std::vector<unsigned>{7, 19, 43};
                for (const double target : targets) {
                    const double samples = std::round(target / qps);
                    if (!(samples >= 1 && samples <= 8192))
                        throw std::runtime_error("query budget outside 1..8192 SPP range");
                    const auto spp = unsigned(samples);
                    for (unsigned seed : seeds) {
                        dispatch(spp, seed); // Warm up independently of reported timings.
                        std::array<double, 3> times{dispatch(spp, seed), dispatch(spp, seed), dispatch(spp, seed)};
                        const auto total = counts();
                        const auto values = check_gpu(image.download());
                        std::vector<Vec3> sums;
                        sums.reserve(pixels);
                        double mse = 0., bias = 0.;
                        for (unsigned i = 0; i < pixels; ++i) {
                            sums.push_back(from_runes(values[i]));
                            for (unsigned c = 0; c < 3; ++c) {
                                const double v = double(values[i][c]) / spp;
                                if (!std::isfinite(v) || v < 0)
                                    throw std::runtime_error("nonfinite/negative transmittance");
                                const double error = v - to_runes(reference[i])[c];
                                mse += error * error;
                                bias += error;
                            }
                        }
                        mse /= 3. * pixels;
                        bias /= 3. * pixels;
                        const std::string name = std::string(method.name) + "-q" + std::to_string(unsigned(target)) +
                                                 "-s" + std::to_string(seed);
                        const Film film(width, height, std::move(sums), spp);
                        write_exr(dir / (name + ".exr"), film);
                        write_png(dir / (name + ".png"), film);
                        auto sorted = times;
                        std::sort(sorted.begin(), sorted.end());
                        Json row{{"color", color},
                                 {"method", method.name},
                                 {"seed", seed},
                                 {"spp", spp},
                                 {"target_queries_per_pixel", target},
                                 {"queries", total[0]},
                                 {"intervals", total[1]},
                                 {"queries_per_pixel", double(total[0]) / pixels},
                                 {"pilot_queries_per_sample", qps},
                                 {"rmse", std::sqrt(mse)},
                                 {"mse", mse},
                                 {"mean_error", bias},
                                 {"mse_times_queries", mse * total[0]},
                                 {"dispatch_ms", sorted[1]},
                                 {"dispatch_samples_ms", times},
                                 {"compile_ms", compile_ms},
                                 {"image", color + "/" + name + ".exr"}};
                        manifest["results"].push_back(row);
                        save_json(output / "results.json", manifest);
                        std::cout << color << ' ' << method.name << " spp=" << spp
                                  << " queries/pixel=" << double(total[0]) / pixels << " rmse=" << std::sqrt(mse)
                                  << " ms=" << sorted[1] << std::endl;
                    }
                }
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
