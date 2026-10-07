#include "volume/functional_sampling.hpp"
#include "volume/volume_arena.hpp"
#include "volume/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace runes;
using namespace sowilo;
using sowilo::test::require;
namespace {
void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
constexpr unsigned count = 8, rows = 8;
constexpr float3 sentinel{13.f, -7.f, .125f};
std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }
std::uint32_t next_word(std::uint32_t &state) {
    state = state * 747796405u + 2891336453u;
    const auto word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
unsigned required_order(std::uint32_t state) {
    auto continuation = [&](unsigned numerator, unsigned denominator) {
        const auto threshold = (0u - denominator) % denominator;
        auto word = next_word(state);
        while (word < threshold) word = next_word(state);
        return word % denominator < numerator;
    };
    unsigned order = 0;
    if (continuation(1u, 10u)) {
        order = 2;
        for (unsigned k = 3; continuation(2u, k); ++k) order = k;
    }
    return order + 1u;
}
std::shared_ptr<DensityGrid> density_fixture() {
    nanovdb::tools::build::FloatGrid grid(0.f);
    auto access = grid.getAccessor();
    for (int x = 0; x <= 4; ++x)
        for (int y = 0; y <= 4; ++y)
            for (int z = 0; z <= 4; ++z) access.setValue({x, y, z}, .25f + .125f * x);
    const auto handle = nanovdb::tools::createNanoGrid(grid, nanovdb::tools::StatsMode::Disable);
    return std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
}
void proof(Device &device) {
    check(VolumeRecordingCapabilities{}.may_have_positive_heterogeneous_extinction,
          "manually assembled tables must conservatively retain heterogeneous extinction");
    Medium source;
    source.kind = MediumKind::Grid;
    source.grid = density_fixture();
    source.emission = {.25f, .5f, .75f};
    const auto zero = pack_volume_tables(std::array{source}, std::array{Volume{}});
    const auto region = zero.meta[0][0];
    check(zero.meta[0][1] == 1u && (zero.meta[region][0] & volume_table::Grid),
          "proof fixture lost its zero-extinction density grid");
    auto capability = [&](const HostVolumeTables &host) {
        validate_volume_tables(host);
        return upload_volume_tables(device, host).recording.may_have_positive_heterogeneous_extinction;
    };
    check(!capability(zero), "zero RGB extinction was not certified");
    const auto cells = zero.meta[region + 1u];
    auto signed_zero = zero;
    for (unsigned j = 0; j < cells[1]; ++j) {
        auto &upper = signed_zero.values[signed_zero.meta[cells[0] + j][1]];
        for (unsigned c = 0; c < 3; ++c) upper[c] = std::bit_cast<float>(0x80000000u);
        upper[3] = 7.f; // Only physical RGB upper bounds participate in this proof.
    }
    check(!capability(signed_zero), "signed zero or unused W lane defeated zero RGB certificate");
    for (unsigned channel = 0; channel < 3; ++channel) {
        auto positive = zero;
        positive.values[positive.meta[cells[0]][1]][channel] = .125f;
        check(capability(positive), "a positive extinction channel was pruned");
        auto subnormal = zero;
        subnormal.values[subnormal.meta[cells[0]][1]][channel] = std::bit_cast<float>(1u);
        check(bits(subnormal.values[subnormal.meta[cells[0]][1]][channel]) == 1u,
              "subnormal proof fixture lost its exact payload");
        check(capability(subnormal), "a positive subnormal extinction channel was pruned");
    }
    // A validated final table may contain non-root cells. Make their storage
    // independent, so the only positive value is outside cell zero.
    auto later_cell = zero;
    const unsigned cell_base = static_cast<unsigned>(later_cell.meta.size());
    const unsigned value_base = static_cast<unsigned>(later_cell.values.size());
    const unsigned original_value = zero.meta[cells[0]][1];
    for (unsigned j = 0; j < 2; ++j) {
        later_cell.meta.push_back({0u, value_base + j * volume_table::cell_value_stride, 0u, 0u});
        for (unsigned row = 0; row < volume_table::cell_value_stride; ++row)
            later_cell.values.push_back(zero.values[original_value + row]);
    }
    later_cell.meta[region + 1u][0] = cell_base;
    later_cell.meta[region + 1u][1] = 2u;
    later_cell.values[value_base + volume_table::cell_value_stride][2] = .25f;
    check(capability(later_cell), "certificate inspected only the first control cell");
    auto varying = zero;
    varying.meta[region][0] = (varying.meta[region][0] & ~volume_table::Grid) | volume_table::ExtinctionVarying;
    check(!capability(varying), "zero non-grid varying extinction was not certified");
    varying.values[varying.meta[cells[0]][1]][1] = .25f;
    check(capability(varying), "non-grid varying extinction was omitted from the certificate");
    auto positive_source = source;
    positive_source.sigma_a = {0, 0, .125f};
    check(capability(pack_volume_tables(std::array{source, positive_source},
                                        std::array{Volume{.medium_index = 0}, Volume{.medium_index = 1}})),
          "certificate inspected only the first region");
    auto unknown = zero;
    unknown.meta[region][0] |= 0x80000000u;
    check(capability(unknown), "unknown region flags must retain the generic path");
    Medium constant;
    constant.kind = MediumKind::Homogeneous;
    constant.sigma_a = {.25f, .5f, .75f};
    check(!capability(pack_volume_tables(std::array{constant}, std::array{Volume{.bounds = {{0, 0, 0}, {2, 4, 4}}}})),
          "positive homogeneous extinction must not imply heterogeneous extinction");
    std::cout << "heterogeneous extinction certificate host proof passed" << std::endl;
}
GpuVolumes fixture(Device &device) {
    Medium homogeneous;
    homogeneous.kind = MediumKind::Homogeneous;
    homogeneous.sigma_a = {.2f, .3f, .4f};
    homogeneous.sigma_s = {.1f, .1f, .1f};
    homogeneous.emission = {.25f, .5f, .75f};
    Medium source;
    source.kind = MediumKind::Grid;
    source.grid = density_fixture();
    source.emission = {.125f, .25f, .5f};
    Medium boundary;
    boundary.kind = MediumKind::Homogeneous;
    boundary.sigma_a = {.5f, .25f, .125f};
    const std::array media{homogeneous, source, boundary};
    const std::array regions{Volume{.medium_index = 0, .bounds = {{0, 0, 0}, {2, 4, 4}}}, Volume{.medium_index = 1},
                             Volume{.medium_index = 2, .bounds = {{0, 0, 0}, {2, 4, 4}}, .boundary_medium = true}};
    const auto result = upload_compact_volumes(device, media, regions);
    check(result.runtime && result.runtime->heterogeneous && result.emissive && result.scattering,
          "native certificate fixture must retain source-grid, emission and homogeneous scattering work");
    check(!result.runtime->tables.recording.may_have_positive_heterogeneous_extinction,
          "native fixture has unexpected positive heterogeneous extinction");
    check(result.runtime->tables.recording.may_have_region(volume_table::Grid | volume_table::Emissive),
          "native certificate fixture omitted source support");
    return result;
}
void parity(Device &device, const std::string &selection) {
    const bool functional = selection == "functional-rrt" || selection == "functional-urm";
    const bool prepared = selection == "urm-prepared";
    const unsigned capacity = prepared ? 0u : 2u;
    const auto uploaded = fixture(device);
    const std::array<float4, count> rays{{{1, 1, 1, 2},
                                          {-1, 1, 1, 3},
                                          {3, 1, 1, .5f},
                                          {20, 1, 1, 1},
                                          {1, 1, 1, 0},
                                          {1, 1, 1, 2},
                                          {std::numeric_limits<float>::infinity(), 1, 1, 1},
                                          {1, 1, 1, 2}}};
    std::array<uint4, count> inputs;
    std::array<std::uint32_t, count> previous;
    for (unsigned i = 0; i < count; ++i) {
        previous[i] = i % 2u ? 17u : 0u;
        inputs[i] = uint4{71u + i, i == 5u ? 1u : 0u, i == 7u ? 3u : 0u, 0u};
    }
    const auto ray_buffer = require(device.create_buffer<float4>(std::span{rays}));
    const auto input_buffer = require(device.create_buffer<uint4>(std::span{inputs}));
    auto output = device.create_buffer<uint4>(count * rows);
    auto required = require(device.create_buffer<std::uint32_t>(std::span{previous}));
    const std::vector<float3> initial(count * std::max(capacity, 1u) + 2u, sentinel);
    auto samples = require(device.create_buffer<float3>(std::span{initial}));
    auto means = require(device.create_buffer<float3>(std::span{initial}));
    std::array<std::vector<uint4>, 2> results;
    std::array<std::vector<std::uint32_t>, 2> requests;
    std::array<std::size_t, 2> nodes{};
    for (unsigned variant = 0; variant < 2; ++variant) {
        // Only one host recording bit differs. Every table/aggregate/input,
        // output and scratch allocation is shared by both recordings.
        auto runtime = std::make_shared<RuntimeVolumes>(*uploaded.runtime);
        if (variant == 0) runtime->tables.recording.may_have_positive_heterogeneous_extinction = true;
        auto volumes = uploaded;
        volumes.runtime = runtime;
        Kernel1D kernel = [=](BufferRead<float4> ray_data, BufferRead<uint4> input_data, BufferWrite<uint4> out,
                              BufferReadWrite<float3> tuples, BufferReadWrite<float3> symmetric,
                              BufferReadWrite<std::uint32_t> needed) {
            using namespace sowilo::gpu;
            using namespace sowilo::gpu::volume;
            const auto id = dispatch_id().x;
            const auto r = ray_data.read(id);
            const auto in = input_data.read(id);
            const auto origin = make_float3(extract<0>(r), extract<1>(r), extract<2>(r));
            const Float3 direction = float3{1, 0, 0};
            const auto limit = extract<3>(r);
            const auto medium = extract<2>(in);
            Var<std::uint32_t> invalid = extract<1>(in), caller_state = extract<0>(in);
            const auto seed = sampling::pcg_step(caller_state);
            TrackingStatistics statistics;
            UrmWorkspace workspace{tuples, symmetric, needed, id, UInt{capacity}};
            auto raw = [](V3 rgb) {
                return make_uint4(bitcast<unsigned>(extract<0>(rgb)), bitcast<unsigned>(extract<1>(rgb)),
                                  bitcast<unsigned>(extract<2>(rgb)), 0u);
            };
            Var<std::uint32_t> scattered = 0u;
            if (functional) {
                const TransmittanceMethod method = selection == "functional-urm"
                                                       ? TransmittanceMethod{workspace}
                                                       : TransmittanceMethod{TransmittanceKind::ResidualRatio};
                Var<runes::float3> beta = float3{1, 1, 1};
                const auto result = sample_functional(volumes, origin, direction, limit, beta, seed, invalid, medium,
                                                      method, Bool{true}, UnitFluence{}, Float3{float3{1, 1, 1}},
                                                      FunctionalSamplingSettings{1, 2, FunctionalGuideKind::Estimator},
                                                      {.statistics = &statistics});
                out.write(id * rows, raw(beta.load()));
                out.write(id * rows + 1u, raw(result.emission.load()));
                out.write(id * rows + 2u, raw(result.guide_factor.load()));
                out.write(id * rows + 3u,
                          raw(make_float3(result.collision.distance.load(), result.joint_distance_denominator.load(),
                                          result.escape_probability.load())));
                scattered.store(cast<unsigned>(result.collision.scattered.load()));
            } else {
                RayOpticalDepth opaque;
                if (prepared) {
                    // Public prepared data is opaque. Its positive majorant
                    // cannot be disproved by the unrelated table certificate.
                    opaque.homogeneous.store(float3{.5f, .75f, 1.f});
                    opaque.heterogeneous_length.store(1.f);
                    opaque.majorant.store(1.f);
                    opaque.mean_mass.store(1.f);
                    opaque.residual_mass.store(1.f);
                }
                const auto value = unbiased_ray_marching(volumes, origin, direction, limit, seed, invalid, medium,
                                                         false, &workspace, &statistics, prepared ? &opaque : nullptr);
                out.write(id * rows, raw(value));
                out.write(id * rows + 1u, raw(Float3{float3{}}));
                out.write(id * rows + 2u, raw(Float3{float3{}}));
                out.write(id * rows + 3u, raw(Float3{float3{}}));
            }
            const auto next = sampling::pcg_step(caller_state);
            out.write(id * rows + 4u, make_uint4(invalid.load(), caller_state.load(), next, scattered.load()));
            out.write(id * rows + 5u,
                      make_uint4(statistics.extinction_queries.load(), statistics.intervals.load(),
                                 statistics.emission_queries.load(), statistics.direct_attempts.load()));
            out.write(id * rows + 6u, make_uint4(statistics.direct_tracking_events.load(),
                                                 statistics.direct_connections.load(), 0u, 0u));
            out.write(id * rows + 7u, make_uint4(needed.read(id), 0u, 0u, 0u));
        };
        check(!kernel.build_error(), "capability parity kernel failed to record");
        nodes[variant] = kernel.ir_function().nodes.size();
        std::cout << selection << " variant=" << variant << " IR_nodes=" << nodes[variant] << " compiling" << std::endl;
        const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
        require(required.upload(std::span<const std::uint32_t>{previous}));
        require(samples.upload(std::span{initial}));
        require(means.upload(std::span{initial}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(ray_buffer, input_buffer, output, samples, means, required), count));
        require(require(device.submit(std::move(commands))).wait());
        results[variant] = require(output.download());
        requests[variant] = require(required.download());
        for (const auto &buffer : {require(samples.download()), require(means.download())})
            for (const auto &v : buffer)
                for (unsigned c = 0; c < 3; ++c)
                    check(bits(v[c]) == bits(sentinel[c]),
                          "zero-extinction/overflow path changed scratch or outer guards");
    }
    check(prepared ? nodes[0] == nodes[1] : nodes[1] < nodes[0],
          prepared ? "opaque prepared path was specialized from table-only knowledge"
                   : "proven zero extinction did not remove the unreachable recorded path");
    for (unsigned i = 0; i < count * rows; ++i)
        for (unsigned c = 0; c < 4; ++c)
            check(results[0][i][c] == results[1][i][c], "capability pruning changed result/error/statistics/RNG bits");
    bool saw_request = false;
    for (unsigned i = 0; i < count; ++i) {
        auto caller = inputs[i][0];
        const auto seed = next_word(caller);
        const auto next = next_word(caller);
        check(results[1][i * rows + 4u][1] == caller && results[1][i * rows + 4u][2] == next,
              "estimator changed the isolated caller RNG stream");
        const auto expected = prepared ? std::max(previous[i], required_order(seed)) : previous[i];
        check(requests[0][i] == expected && requests[1][i] == expected,
              "capability pruning cleared a previous request or lost an opaque-prefix request");
        saw_request |= expected > previous[i];
    }
    check((results[1][5u * rows + 4u][0] & 1u) != 0u, "pre-existing failure was cleared");
    // Invalid geometry is compared bit-for-bit with the original path above;
    // do not invent a new failure convention for opaque prepared input.
    if (prepared)
        check(saw_request, "opaque positive-majorant fixture did not request real URM capacity");
    else {
        check(results[1][5u][1] > 0u, "valid ray did not perform actual interval traversal");
        for (const unsigned i : {0u, 1u, 2u, 3u, 4u, 7u})
            check(results[1][i * rows + 4u][0] == 0u, "finite capability fixture reported numerical failure");
        if (functional) {
            for (const unsigned i : {0u, 2u})
                for (unsigned c = 0; c < 3; ++c)
                    check(std::bit_cast<float>(results[1][i * rows + 1u][c]) > 0.f,
                          "homogeneous or zero-extinction grid source emission disappeared");
        } else {
            check(std::bit_cast<float>(results[1][0][0]) < 1.f, "homogeneous absorption was bypassed");
            check(std::bit_cast<float>(results[1][7u * rows][0]) < std::bit_cast<float>(results[1][0][0]),
                  "boundary-medium activation was bypassed");
            check(results[1][2u * rows][0] == bits(1.f), "source-only grid acquired extinction");
        }
    }
    std::cout << "heterogeneous extinction capability " << selection << " bit parity passed; samples=" << count
              << " kernels=2 dispatches=2" << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "vulkan";
        const std::string selection = argc > 2 ? argv[2] : "proof";
        check(argc <= 3 && backend == "vulkan", "capability checks require vulkan and one exact selector");
        check(selection == "proof" || selection == "functional-rrt" || selection == "functional-urm" ||
                  selection == "urm" || selection == "urm-prepared",
              "unknown capability selector");
        auto device = sowilo::test::device(backend);
        if (selection == "proof")
            proof(device);
        else
            parity(device, selection);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
