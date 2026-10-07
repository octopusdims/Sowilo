#include "volume_urm_fold_reference.hpp"
#include "volume/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

using namespace runes;
using namespace sowilo;
using sowilo::test::require;
namespace {
constexpr unsigned count = 64, rows = 10;
constexpr float3 sentinel{13.f, -7.f, .125f};
void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }
void same_rgb(const float3 &a, const float3 &b, const std::string &label) {
    // float3 has alignment padding; compare its three written components only.
    for (unsigned c = 0; c < 3; ++c) {
        check(std::isfinite(a[c]) && std::isfinite(b[c]), label + " nonfinite RGB");
        check(bits(a[c]) == bits(b[c]), label + " RGB bit mismatch");
    }
}
struct Order {
    unsigned value{};
    std::uint32_t state{};
};
Order host_order(std::uint32_t seed) {
    // Independent integer implementation of the documented rational roulette.
    auto state = seed;
    auto next = [&] {
        state = state * 747796405u + 2891336453u;
        const auto word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    };
    auto continuation = [&](unsigned numerator, unsigned denominator) {
        const unsigned threshold = (0u - denominator) % denominator;
        auto word = next();
        while (word < threshold) word = next();
        return word % denominator < numerator;
    };
    unsigned order = 0;
    if (continuation(1u, 10u)) {
        order = 2;
        for (unsigned k = 3; continuation(2u, k); ++k) order = k;
    }
    return {order, state};
}
std::uint32_t advance(std::uint32_t state, unsigned tuples) {
    for (unsigned i = 0; i < tuples; ++i) state = state * 747796405u + 2891336453u;
    return state;
}
struct Fixture {
    std::shared_ptr<const DensityGrid> density;
    Fixture() {
        nanovdb::tools::build::FloatGrid rho(0.f);
        auto a = rho.getAccessor();
        // Nonlinear spatial extinction prevents an endpoint correction or
        // a shared stratified offset from accidentally becoming a constant.
        for (int x = 0; x <= 8; ++x)
            for (int y = 0; y <= 8; ++y)
                for (int z = 0; z <= 8; ++z) a.setValue({x, y, z}, .125f + .03125f * z * z);
        const auto grid = nanovdb::tools::createNanoGrid(rho, nanovdb::tools::StatsMode::Disable);
        density = std::make_shared<DensityGrid>(prepare_density_grid(grid, {}));
    }
    GpuVolumes upload(Device &device, bool high) const {
        Medium medium;
        medium.kind = MediumKind::Grid;
        medium.grid = density;
        medium.sigma_a = high ? Vec3{.75f, 1.25f, 1.75f} : Vec3{.005f, .01f, .015f};
        Volume region{.medium_index = 0, .bounds = {{0, 0, 0}, {8, 8, 8}}};
        return upload_compact_volumes(device, std::array{medium}, std::array{region}, nullptr,
                                      {.kind = VolumeControlKind::Constant, .resolution = 1});
    }
};
struct Snapshot {
    unsigned capacity{};
    std::vector<uint4> values;
    std::vector<std::uint32_t> required;
    std::vector<float3> samples, means, witness;
};
void contract(Device &device, const std::string &selection) {
    const bool biased = selection == "biased", high = selection != "low-taps";
    Fixture fixture;
    const auto volumes = fixture.upload(device, high);
    std::array<float4, count> ray_data;
    std::array<uint4, count> inputs;
    std::array<Order, count> expected;
    unsigned maximum_needed = 1, zero_count = 0, positive_count = 0;
    std::uint32_t next_seed = 1;
    for (unsigned i = 0; i < count; ++i) {
        // Interior clipped endpoints, a support-crossing boundary, vacuum,
        // and a pre-existing sticky failure all use the same single call.
        ray_data[i] = i < 32   ? float4{3.f, 3.f, 1.25f, 2.125f}
                      : i < 48 ? float4{3.f, 3.f, -1.25f, 4.375f}
                      : i < 56 ? float4{20.f, 3.f, 1.25f, 2.125f}
                               : float4{3.f, 3.f, 2.25f, 2.375f};
        Order found;
        std::uint32_t seed;
        for (;;) {
            seed = next_seed++;
            found = host_order(seed);
            if (found.value <= 5 && ((found.value != 0) == ((i & 1u) != 0))) break;
            check(next_seed < 100000u, "bounded deterministic order seed search exhausted");
        }
        expected[i] = found;
        inputs[i] = uint4{seed, i == 63u ? 1u : 0u, i % 4u == 0 ? 2u : 0u, 0u};
        if (i < 48u || (i >= 56u && i != 63u)) {
            zero_count += found.value == 0;
            positive_count += found.value > 0;
            if (!biased) maximum_needed = std::max(maximum_needed, found.value + 1u);
        }
    }
    check(zero_count > 0 && positive_count > 0 && maximum_needed <= 6u,
          "deterministic seeds miss bounded zero/positive roulette orders");
    if (!biased) check(maximum_needed >= 3u, "scratch overflow coverage absent");
    const auto rays = require(device.create_buffer<float4>(std::span{ray_data}));
    const auto in = require(device.create_buffer<uint4>(std::span{inputs}));
    const std::array<unsigned, 3> capacities{1u, maximum_needed, maximum_needed + 8u};
    std::array<std::vector<Snapshot>, 2> results;
    std::array<std::size_t, 2> nodes{};
    for (unsigned variant = 0; variant < 2; ++variant) {
        Kernel1D kernel = [=](BufferRead<float4> rays_in, BufferRead<uint4> inputs_in, BufferWrite<uint4> out,
                              BufferReadWrite<std::uint32_t> need, BufferReadWrite<float3> samples,
                              BufferReadWrite<float3> means, BufferReadWrite<float3> witness_samples,
                              Uniform<std::uint32_t> cap) {
            using namespace sowilo::gpu;
            using namespace sowilo::gpu::volume;
            const auto id = dispatch_id().x, base = id * cap.value();
            const auto r = rays_in.read(id);
            const auto input = inputs_in.read(id);
            const auto origin = make_float3(extract<0>(r), extract<1>(r), extract<2>(r));
            const Float3 direction = float3{0, 0, 1};
            const auto limit = extract<3>(r);
            const auto seed = extract<0>(input);
            Var<std::uint32_t> invalid = extract<1>(input);
            // Prepared depth comes from the real Walker, never a synthetic
            // guide mass. Its queries are outside both compared call counters.
            Walker preparation(volumes, origin, direction, limit);
            const auto ray = measure_optical_depth(preparation, limit, invalid);
            const UInt prepared_invalid = invalid.load();
            Var<std::uint32_t> witness_invalid = invalid.load();
            TrackingStatistics statistics, witness_statistics;
            UrmWorkspace workspace{samples, means, need, id, cap.value()};
            Var<runes::float3> value = float3{};
            // Host choice records only one of the two exact entry points.
            if (variant == 0u)
                value.store(unbiased_ray_marching_unfolded_reference(volumes, origin, direction, limit, seed, invalid,
                                                                     UInt{0u}, biased, &workspace, &statistics, &ray));
            else
                value.store(unbiased_ray_marching(volumes, origin, direction, limit, seed, invalid, UInt{0u}, biased,
                                                  &workspace, &statistics, &ray));
            // A separately seeded tuple witness observes the actual ordered
            // tuple bits and query footprint without editing either entry.
            Walker witness_walker(volumes, origin, direction, limit, UInt{0u}, false, &witness_statistics, false);
            Var<std::uint32_t> state = seed, order = 0u, taps = 0u;
            Var<runes::float3> endpoint = float3{}, simple_result = float3{1, 1, 1};
            if_(ray.majorant.load() > 0.f, [&] {
                taps.store(urm_tuple_size(ray.residual_mass.load(), biased));
                if (!biased) order.store(urm_order(state));
                const auto needed = order.load() + 1u;
                Var<bool> fits = true;
                if (!biased) fits.store(needed <= cap.value());
                if_(fits.load(), [&] {
                    if_(taps.load() >= 6u, [&] {
                        endpoint.store(
                            urm_endpoint_difference(witness_walker, limit, ray.mean_mass.load(), witness_invalid));
                    });
                    for_(needed, [&](UInt i) {
                        const auto tuple = urm_tuple(witness_walker, limit, ray.mean_mass.load(), taps.load(), state,
                                                     witness_invalid, endpoint.load());
                        witness_samples.write(base + i, tuple);
                        if_(i == 0u, [&] { simple_result.store(urm_exp(tuple)); });
                    });
                });
            });
            simple_result.store(simple_result.load() * (exponential(ray.homogeneous.load(), Float{1.f})));
            auto raw = [&](V3 rgb) {
                return make_uint4(bitcast<unsigned>(extract<0>(rgb)), bitcast<unsigned>(extract<1>(rgb)),
                                  bitcast<unsigned>(extract<2>(rgb)), 0u);
            };
            out.write(id * rows, raw(value.load()));
            out.write(id * rows + 1u, raw(simple_result.load()));
            out.write(id * rows + 2u, raw(endpoint.load()));
            out.write(id * rows + 3u,
                      make_uint4(order.load(), taps.load(), cast<unsigned>(ray.majorant.load() > 0.f), state.load()));
            out.write(id * rows + 4u, make_uint4(invalid.load(), witness_invalid.load(), prepared_invalid, 0u));
            out.write(id * rows + 5u,
                      make_uint4(bitcast<unsigned>(ray.mean_mass.load()), bitcast<unsigned>(ray.residual_mass.load()),
                                 bitcast<unsigned>(ray.heterogeneous_length.load()), 0u));
            out.write(id * rows + 6u,
                      make_uint4(statistics.extinction_queries.load(), statistics.intervals.load(),
                                 statistics.emission_queries.load(), statistics.direct_attempts.load()));
            out.write(id * rows + 7u, make_uint4(statistics.direct_tracking_events.load(),
                                                 statistics.direct_connections.load(), 0u, 0u));
            out.write(id * rows + 8u,
                      make_uint4(witness_statistics.extinction_queries.load(), witness_statistics.intervals.load(),
                                 witness_statistics.emission_queries.load(),
                                 witness_statistics.direct_attempts.load()));
            out.write(id * rows + 9u, make_uint4(witness_statistics.direct_tracking_events.load(),
                                                 witness_statistics.direct_connections.load(), 0u, 0u));
        };
        check(!kernel.build_error(), "URM fold parity kernel recording failed");
        nodes[variant] = kernel.ir_function().nodes.size();
        std::cout << "URM fold " << selection << " variant=" << variant << " IR_nodes=" << nodes[variant]
                  << " captures=" << kernel.captures().size()
                  << " private_allocations=" << kernel.ir_function().private_allocations.size() << " compile start"
                  << std::endl;
        const auto begin = std::chrono::steady_clock::now();
        const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
        std::cout << "URM fold " << selection << " variant=" << variant << " compile end hostcompile_ms="
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()
                  << std::endl;
        for (const auto size : capacities) {
            const auto label =
                "URM fold " + selection + " variant=" + std::to_string(variant) + " capacity=" + std::to_string(size);
            const std::size_t slots = std::size_t(count) * size;
            std::vector<float3> initial(slots + 2u, sentinel);
            std::vector<std::uint32_t> previous(count);
            for (unsigned i = 0; i < count; ++i) previous[i] = inputs[i][2];
            auto output = device.create_buffer<uint4>(count * rows);
            auto required = require(device.create_buffer<std::uint32_t>(std::span{previous}));
            auto samples = require(device.create_buffer<float3>(std::span{initial}));
            auto means = require(device.create_buffer<float3>(std::span{initial}));
            auto witness = require(device.create_buffer<float3>(std::span{initial}));
            auto capacity = device.create_uniform(std::uint32_t{size});
            CommandEncoder commands;
            require(commands.update(capacity, size));
            std::cout << label << " dispatch/submit start" << std::endl;
            require(commands.dispatch(pipeline(rays, in, output, required, samples, means, witness, capacity), count));
            auto submission = require(device.submit(std::move(commands)));
            std::cout << label << " wait start" << std::endl;
            require(submission.wait());
            std::cout << label << " readback start" << std::endl;
            results[variant].push_back({size, require(output.download()), require(required.download()),
                                        require(samples.download()), require(means.download()),
                                        require(witness.download())});
            std::cout << label << " readback end" << std::endl;
        }
    }
    if (!biased)
        check(nodes[1] < nodes[0], "URM tuple fold did not reduce recorded IR");
    else
        check(nodes[1] == nodes[0], "unchanged biased URM recorded different IR");
    bool saw_positive_residual = false, saw_negative_residual = false, saw_nonzero_endpoint = false;
    unsigned observed_growth = 0;
    for (unsigned attempt = 0; attempt < capacities.size(); ++attempt) {
        const auto &a = results[0][attempt], &b = results[1][attempt];
        for (const auto *snapshot : {&a, &b})
            for (unsigned i = 0; i < count; ++i)
                for (unsigned row = 0; row < 3; ++row)
                    for (unsigned c = 0; c < 3; ++c)
                        check(std::isfinite(std::bit_cast<float>(snapshot->values[i * rows + row][c])),
                              "URM output/endpoint witness nonfinite RGB");
        check(a.capacity == b.capacity && a.values == b.values && a.required == b.required,
              "URM fold raw RGB/status/order/taps/RNG-witness/statistics parity");
        for (std::size_t j = 0; j < a.samples.size(); ++j) {
            same_rgb(a.samples[j], b.samples[j], "samples parity");
            same_rgb(a.means[j], b.means[j], "means parity");
            same_rgb(a.witness[j], b.witness[j], "tuple witness parity");
        }
        for (unsigned i = 0; i < count; ++i) {
            const auto at = i * rows;
            const auto base = std::size_t(i) * a.capacity;
            const auto meta = a.values[at + 3u], status = a.values[at + 4u];
            const bool active = meta[2] != 0, fits = biased || meta[0] + 1u <= a.capacity;
            const unsigned order = active && !biased ? expected[i].value : 0u;
            check(meta[0] == order, "independent integer roulette witness differs");
            check(status[0] == inputs[i][1] && status[1] == inputs[i][1] && status[2] == inputs[i][1],
                  "URM sticky/valid numerical status changed");
            check(active == ((i < 48u || i >= 56u) && i != 63u), "physical support/vacuum witness wrong");
            if (active) check(high ? meta[1] >= 6u : meta[1] < 6u, "fixture misses intended tap branch");
            const unsigned tuple_count = active && fits ? (biased ? 1u : order + 1u) : 0u;
            const auto start_state = active && !biased ? expected[i].state : inputs[i][0];
            check(meta[3] == advance(start_state, tuple_count), "independent PCG tuple draw witness differs");
            const auto prior = inputs[i][2];
            const auto request = active && !biased && !fits ? std::max(prior, order + 1u) : prior;
            check(a.required[i] == request, "URM workspace request does not preserve maximum");
            if (attempt == 0u) observed_growth = std::max(observed_growth, request);
            for (unsigned c = 0; c < 4; ++c) {
                check(a.values[at + 6u][c] == a.values[at + 8u][c] && a.values[at + 7u][c] == a.values[at + 9u][c],
                      "target/witness six query statistics differ");
                if (!tuple_count)
                    check(a.values[at + 6u][c] == 0u && a.values[at + 7u][c] == 0u,
                          "overflow/vacuum executed tuple or endpoint queries");
            }
            if (active && fits) {
                check(a.values[at + 6u][0] >= tuple_count * meta[1], "scalar query count misses tuple taps");
                if (high && i < 32u) {
                    check(a.values[at + 6u][0] == tuple_count * meta[1] + 2u,
                          "clipped high-taps endpoints not evaluated exactly once");
                    for (unsigned c = 0; c < 3; ++c)
                        saw_nonzero_endpoint |= std::bit_cast<float>(a.values[at + 2u][c]) != 0.f;
                }
            }
            if (!active || !fits || order == 0u || biased)
                check(a.values[at] == a.values[at + 1u], "single tuple/overflow/vacuum result differs from witness");
            for (unsigned j = 0; j < a.capacity; ++j) {
                const bool written = active && fits && !biased && order > 0u && j <= order;
                if (written) {
                    same_rgb(a.samples[base + j], a.witness[base + j], "actual ordered tuple RNG fingerprint");
                    for (unsigned pivot = 0; pivot <= order; ++pivot) {
                        const float residual = a.samples[base + j][0] - a.samples[base + pivot][0];
                        saw_positive_residual |= residual > 0.f;
                        saw_negative_residual |= residual < 0.f;
                    }
                } else {
                    same_rgb(a.samples[base + j], sentinel, "samples unwritten sentinel");
                    same_rgb(a.means[base + j], sentinel, "means unwritten sentinel");
                }
            }
            if (attempt == 2u) {
                const auto &resolved = results[0][1];
                check(a.values[at] == resolved.values[at] && a.values[at + 4u] == resolved.values[at + 4u],
                      "capacity replay changes RGB/status");
                for (unsigned j = 0; !biased && active && order > 0 && j <= order; ++j) {
                    same_rgb(a.samples[base + j], resolved.samples[std::size_t(i) * resolved.capacity + j],
                             "capacity replay samples");
                    same_rgb(a.means[base + j], resolved.means[std::size_t(i) * resolved.capacity + j],
                             "capacity replay means");
                }
            }
        }
        for (const auto *buffer : {&a.samples, &a.means, &a.witness}) {
            same_rgb((*buffer)[std::size_t(count) * a.capacity], sentinel, "scratch outer guard 0");
            same_rgb((*buffer)[std::size_t(count) * a.capacity + 1u], sentinel, "scratch outer guard 1");
        }
    }
    if (!biased) {
        check(observed_growth == maximum_needed, "limited replay did not observe real maximum workspace request");
        check(saw_positive_residual && saw_negative_residual,
              "nonuniform tuples fail to exercise both signed pivot residuals");
    }
    if (high) check(saw_nonzero_endpoint, "nonlinear physical endpoint correction accidentally vanished");
    std::cout << "URM fold " << selection << " passed samples=" << count << " kernels=2 dispatches=6"
              << " baseline_IR=" << nodes[0] << " candidate_IR=" << nodes[1] << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "vulkan";
        const std::string selection = argc > 2 ? argv[2] : "all";
        check(argc <= 3 && backend == "vulkan", "URM fold parity usage: vulkan [all|low-taps|endpoint-taps|biased]");
        check(selection == "all" || selection == "low-taps" || selection == "endpoint-taps" || selection == "biased",
              "unknown URM fold parity selector");
        auto device = sowilo::test::device(backend);
        for (const char *name : {"low-taps", "endpoint-taps", "biased"})
            if (selection == "all" || selection == name) contract(device, name);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
