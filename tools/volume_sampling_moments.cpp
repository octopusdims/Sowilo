#include "app/device.hpp"
#include "volume/functional_sampling.hpp"
#include "volume/density_grid.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>

using namespace sowilo;
using namespace runes;
int main(int argc, char **argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: sowilo_volume_sampling_moments OUTPUT.json");
        Context context;
        register_native_backends(context);
        auto device = check_gpu(create_backend_device(context, select_backend(context, "auto")));
        nanovdb::tools::build::FloatGrid source(0.f);
        auto accessor = source.getAccessor();
        for (int x = 0; x < 8; ++x)
            for (int y = 0; y < 8; ++y)
                for (int z = 0; z < 8; ++z) accessor.setValue({x, y, z}, .2f + .2f * x);
        auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
        auto grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
        grid->hierarchy.majorants.resize(1);
        grid->hierarchy.majorants[0].children = 0;
        grid->hierarchy.majorants[0].average = .9f;
        constexpr unsigned count = 131072;
        auto weights = device.create_buffer<float3>(count);
        auto counts = device.create_buffer<uint2>(count);
        nlohmann::json results = {
            {"device", device.name()},
            {"samples", count},
            {"fixture", "Conservative linear-density slab; exact escape+scattering integral is 1 in every channel"},
            {"runs", nlohmann::json::array()}};
        for (bool colored : {false, true}) {
            const auto sigma = colored ? Vec3{.5f, 2.f, 4.f} : Vec3{2.f, 2.f, 2.f};
            const std::array media{Medium{.kind = MediumKind::Grid, .sigma_s = sigma, .grid = grid}};
            const std::array regions{Volume{.medium_index = 0}};
            const auto volumes = upload_compact_volumes(device, media, regions);
            for (const auto settings :
                 std::array<FunctionalSamplingSettings, 6>{{{1, 1}, {2, 1}, {4, 1}, {8, 1}, {2, 4}, {4, 4}}})
                for (auto mode :
                     {TransmittanceKind::ResidualRatio, TransmittanceKind::Ratio, TransmittanceKind::Delta}) {
                    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<uint2> counters) {
                        using namespace sowilo::gpu;
                        const auto id = dispatch_id().x;
                        Var<std::uint32_t> invalid = 0u;
                        Var<runes::float3> beta = float3{1, 1, 1};
                        volume::TrackingStatistics cost;
                        (void)volume::sample_functional(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}},
                                                        Float{11.f}, beta, sampling::pcg_hash(id + 5297u), invalid,
                                                        UInt{0u}, mode, Bool{true}, volume::UnitFluence{},
                                                        Float3{float3{1, 1, 1}}, settings, {.statistics = &cost});
                        out.write(id, beta.load());
                        counters.write(id, make_uint2(cost.extinction_queries.load(), invalid.load()));
                    };
                    const auto pipeline = check_gpu(device.compile(kernel));
                    CommandEncoder commands;
                    check_gpu(commands.dispatch(pipeline(weights, counts), count));
                    check_gpu(check_gpu(device.submit(std::move(commands))).wait());
                    const auto values = check_gpu(weights.download());
                    std::uint64_t queries = 0;
                    for (const auto v : check_gpu(counts.download())) {
                        if (v[1]) throw std::runtime_error("sampling numerical failure");
                        queries += v[0];
                    }
                    auto row = nlohmann::json{{"colored", colored},
                                              {"mode", transmittance_name(mode)},
                                              {"guide_rate", settings.guide_rate},
                                              {"quadrature_samples", settings.quadrature_samples},
                                              {"queries_per_sample", double(queries) / count},
                                              {"channels", nlohmann::json::array()}};
                    for (unsigned c = 0; c < 3; ++c) {
                        double sum = 0, square = 0;
                        std::vector<float> ordered;
                        ordered.reserve(count);
                        for (const auto v : values) {
                            sum += v[c];
                            square += double(v[c]) * v[c];
                            ordered.push_back(v[c]);
                        }
                        std::sort(ordered.begin(), ordered.end());
                        const double mean = sum / count, variance = square / count - mean * mean;
                        row["channels"].push_back({{"mean", mean},
                                                   {"variance", variance},
                                                   {"standard_error", std::sqrt(variance / count)},
                                                   {"p99", ordered[unsigned(.99 * count)]},
                                                   {"p999", ordered[unsigned(.999 * count)]},
                                                   {"maximum", ordered.back()}});
                    }
                    std::cout << row.dump() << '\n';
                    results["runs"].push_back(std::move(row));
                }
        }
        std::ofstream file(argv[1]);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file << results.dump(2) << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
