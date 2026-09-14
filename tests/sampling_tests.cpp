#include "sampler/path_sampler.hpp"
#include "test_device.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <vector>

using namespace runes;
using sowilo::test::require;
namespace {
void check(bool pass, const char *message) { if (!pass) throw std::runtime_error(message); }
void vectors() {
    using namespace sowilo::sampling;
    static_assert(camera_dimensions == 2 && bounce_dimensions == 8);
    static_assert(static_cast<std::uint32_t>(BounceDimension::light_selection) == 0 &&
        static_cast<std::uint32_t>(BounceDimension::light_index) == 1 &&
        static_cast<std::uint32_t>(BounceDimension::light_u) == 2 &&
        static_cast<std::uint32_t>(BounceDimension::light_v) == 3 &&
        static_cast<std::uint32_t>(BounceDimension::bsdf_component) == 4 &&
        static_cast<std::uint32_t>(BounceDimension::bsdf_u) == 5 &&
        static_cast<std::uint32_t>(BounceDimension::bsdf_v) == 6 &&
        static_cast<std::uint32_t>(BounceDimension::roulette) == 7);
    constexpr std::array inputs{0u, 1u, 2u, 3u, 0xffffffffu, 0x80000000u, 0x12345678u, 0xdeadbeefu};
    // Fixed outputs of the published 32-bit RXS-M-XS permutation, also evaluated
    // using independent integer arithmetic with explicit modulo 2^32.
    constexpr std::array hashes{0x07bb2fe2u, 0xa8beea3cu, 0x7a7ecc88u, 0x7f0ef6bcu,
        0xe62a4902u, 0x21c72646u, 0x995312e1u, 0x67299972u};
    for (unsigned i = 0; i != inputs.size(); ++i)
        check(sowilo::sampling::pcg_hash(inputs[i]) == hashes[i], "PCG fixed hash vector");
    constexpr std::array sequence{0x07bb2fe2u, 0x22b6b6bcu, 0x3bf6e0b1u, 0x572f7439u,
        0x86fc4ddcu, 0x34659162u, 0x68794667u, 0xdde7c4d9u};
    std::uint32_t state = 0;
    for (const auto expected : sequence)
        check(sowilo::sampling::pcg_step(state) == expected, "PCG state sequence");
}
void gpu_sequence(Device &device) {
    constexpr std::uint32_t pixels = 35, samples = 13, dimensions = 34, seed = 0xdeadbeef;
    auto output = device.create_buffer<float>(pixels * samples * dimensions);
    auto raw_output = device.create_buffer<std::uint32_t>(pixels * samples * 4);
    Kernel2D kernel = [=](BufferWrite<float> out, BufferWrite<std::uint32_t> raw, Uniform<uint3> batch) {
        const auto values = batch.value();
        const auto first = extract<0>(values), count = extract<1>(values), seed_value = extract<2>(values);
        const auto pixel = dispatch_id().y * 7u + dispatch_id().x;
        for_(count, [&](UInt offset) {
            const auto sample = first + offset;
            sowilo::gpu::PathSampler rng{seed_value, pixel, sample};
            const auto base = (pixel * samples + sample) * dimensions;
            out.write(base, rng.next()); out.write(base + 1u, rng.next());
            for_(4u, [&](UInt bounce) {
                const auto draws = rng.bounce();
                raw.write((pixel * samples + sample) * 4u + bounce, draws.selection_raw);
                for (unsigned d = 0; d != sowilo::sampling::bounce_dimensions; ++d)
                    out.write(base + 2u + bounce * sowilo::sampling::bounce_dimensions + d, draws[d]);
            });
        });
    };
    const auto pipeline = require(device.compile(kernel));
    auto batch = device.create_uniform(uint3{});
    auto dispatch = [&](std::uint32_t first, std::uint32_t count, ThreadgroupSize group) {
        CommandEncoder commands;
        require(commands.update(batch, uint3{first, count, seed}));
        require(commands.dispatch(pipeline(output, raw_output, batch), DispatchSize::two(7, 5), group));
        require(require(device.submit(std::move(commands))).wait());
    };
    dispatch(0, samples, ThreadgroupSize::two(4, 4));
    const auto all = require(output.download());
    const auto all_raw = require(raw_output.download());
    for (std::uint32_t p = 0; p != pixels; ++p)
        for (std::uint32_t s = 0; s != samples; ++s) {
            sowilo::sampling::Pcg32 reference{seed, p, s};
            for (std::uint32_t d = 0; d != dimensions; ++d) {
                const auto actual = all[(p * samples + s) * dimensions + d];
                const auto raw = reference.next_u32();
                const auto expected = static_cast<float>(raw >> 8u) * 0x1p-24f;
                check(actual >= 0.f && actual < 1.f, "random number outside [0,1)");
                check(std::bit_cast<std::uint32_t>(actual) == std::bit_cast<std::uint32_t>(expected),
                    "CPU/GPU PCG mismatch");
                if (d >= 2 && (d - 2) % sowilo::sampling::bounce_dimensions == 0)
                    check(all_raw[(p * samples + s) * 4 + (d - 2) / sowilo::sampling::bounce_dimensions] == raw,
                          "bounce source selection must retain all 32 bits of its existing draw");
            }
        }
    require(output.upload(std::vector<float>(all.size(), -1.f)));
    // Reordered batches model preview cadence and use a different group shape.
    dispatch(5, 8, ThreadgroupSize::two(7, 1));
    dispatch(0, 5, ThreadgroupSize::two(1, 5));
    check(require(output.download()) == all, "batch order or dispatch group changed samples");
    check(require(raw_output.download()) == all_raw, "batch order or dispatch group changed raw source draws");

    auto sums = require(device.create_buffer<float>(std::vector<float>(pixels, 0.f)));
    Kernel1D accumulate = [](BufferReadWrite<float> sums, Uniform<uint3> batch) {
        const auto p = dispatch_id().x;
        const auto b = batch.value();
        Float total = sums.read(p);
        for_(extract<1>(b), [&](UInt s) {
            sowilo::gpu::PathSampler rng{extract<2>(b), p, extract<0>(b) + s};
            total += rng.next();
        });
        sums.write(p, total);
    };
    const auto accumulate_pipeline = require(device.compile(accumulate));
    auto add_batch = [&](std::uint32_t first, std::uint32_t count) {
        CommandEncoder commands;
        require(commands.update(batch, uint3{first, count, seed}));
        require(commands.dispatch(accumulate_pipeline(sums, batch), pixels));
        require(require(device.submit(std::move(commands))).wait());
    };
    add_batch(0, samples);
    const auto one_batch = require(sums.download());
    require(sums.upload(std::vector<float>(pixels, 0.f)));
    add_batch(0, 5); add_batch(5, 8);
    check(require(sums.download()) == one_batch, "batching changed sequential FP32 sums");
    for (std::uint32_t p = 0; p != pixels; ++p) {
        float expected = 0;
        for (std::uint32_t s = 0; s != samples; ++s) {
            sowilo::sampling::Pcg32 rng{seed, p, s}; expected += rng.next();
        }
        check(one_batch[p] == expected, "GPU sample sum differs from CPU sequence");
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        vectors(); auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        gpu_sequence(device);
        std::cout << "PCG fixed vectors, CPU/GPU sequence and batch/group invariance passed\n";
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
