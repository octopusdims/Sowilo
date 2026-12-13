#include "integrator/path_samples.hpp"
#include "test_device.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <vector>

using namespace runes;
using sowilo::test::require;
namespace {
void check(bool pass, const char *message) {
    if (!pass) throw std::runtime_error(message);
}
void invalid_modes(Device &device) {
    for (const auto value : {-1, 99}) {
        bool rejected = false;
        try {
            (void)sowilo::prepare_sampler(device, static_cast<sowilo::SamplerKind>(value), 0u);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "sampler preparation accepted an unknown mode");
    }
}
void vectors() {
    using namespace sowilo::path_sampling;
    static_assert(sowilo::sampling::unit_float(0u) == 0.f);
    static_assert(sowilo::sampling::unit_float(255u) == 0.f);
    static_assert(sowilo::sampling::unit_float(256u) == 0x1p-24f);
    static_assert(sowilo::sampling::unit_float(0xffffffffu) == 1.f - 0x1p-24f);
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
    for (const auto expected : sequence) check(sowilo::sampling::pcg_step(state) == expected, "PCG state sequence");
    // Fixed unscrambled Sobol words from the pinned Joe-Kuo matrices verify the
    // additional dimensions independently of the host/device shared lookup table.
    constexpr std::array<std::uint32_t, 3> dimensions{32u, 63u, 127u};
    constexpr std::array<std::uint32_t, 3> high_bit{0xe4014db3u, 0x121d6761u, 0xa0e541bfu};
    constexpr std::array<std::uint32_t, 3> all_bits{0x4f67f005u, 0x5ff5f5dfu, 0x1fb9cea9u};
    for (unsigned i = 0; i < dimensions.size(); ++i) {
        const auto d = dimensions[i];
        const auto scramble = sowilo::sampling::sobol_word(0, 0, 0, d);
        check((sowilo::sampling::sobol_word(0, 0, 0x80000000u, d) ^ scramble) == high_bit[i],
              "Sobol high index bit differs from the published direction matrix");
        check((sowilo::sampling::sobol_word(0, 0, 0xffffffffu, d) ^ scramble) == all_bits[i],
              "Sobol full index differs from the published direction matrix");
    }
}
void device_sequence(Device &device, sowilo::SamplerKind kind, std::uint64_t seed) {
    constexpr std::uint32_t pixels = 35, samples = 13;
    constexpr std::uint32_t dimensions = 2 + 4 * sowilo::path_sampling::bounce_dimensions;
    const auto prepared = sowilo::prepare_sampler(device, kind, seed);
    auto output = device.create_buffer<float>(pixels * samples * dimensions);
    auto raw_output = device.create_buffer<std::uint32_t>(pixels * samples * 4);
    Kernel2D kernel = [=](BufferWrite<float> out, BufferWrite<std::uint32_t> raw, Uniform<uint2> batch) {
        const auto values = batch.value();
        const auto first = extract<0>(values), count = extract<1>(values);
        const auto pixel = dispatch_id().y * 7u + dispatch_id().x;
        for_(count, [&](UInt offset) {
            const auto sample = first + offset;
            auto rng = prepared.create(pixel, sample);
            const auto base = (pixel * samples + sample) * dimensions;
            const auto camera = rng.next_2d();
            out.write(base, extract<0>(camera));
            out.write(base + 1u, extract<1>(camera));
            for_(4u, [&](UInt bounce) {
                const auto draws = sowilo::path_sampling::sample_bounce(rng);
                raw.write((pixel * samples + sample) * 4u + bounce, draws.selection_raw);
                for (unsigned d = 0; d != sowilo::path_sampling::bounce_dimensions; ++d)
                    out.write(base + 2u + bounce * sowilo::path_sampling::bounce_dimensions + d, draws[d]);
            });
        });
    };
    auto batch = device.create_uniform(uint2{});
    auto dispatch = [&](std::uint32_t first, std::uint32_t count, ThreadgroupSize group) {
        const auto pipeline = require(device.compile(kernel.with_block_size(group)));
        CommandEncoder commands;
        require(commands.update(batch, uint2{first, count}));
        require(commands.dispatch(pipeline(output, raw_output, batch), DispatchSize::two(7, 5)));
        require(require(device.submit(std::move(commands))).wait());
    };
    dispatch(0, samples, ThreadgroupSize::two(4, 4));
    const auto all = require(output.download());
    const auto all_raw = require(raw_output.download());
    for (std::uint32_t p = 0; p != pixels; ++p)
        for (std::uint32_t s = 0; s != samples; ++s) {
            sowilo::sampling::Pcg32 reference{static_cast<std::uint32_t>(seed), p, s,
                                              static_cast<std::uint32_t>(seed >> 32)};
            for (std::uint32_t d = 0; d != dimensions; ++d) {
                const auto actual = all[(p * samples + s) * dimensions + d];
                const auto k = d >= 2 ? (d - 2) / sowilo::path_sampling::bounce_dimensions : 0;
                const auto pos = d >= 2 ? (d - 2) % sowilo::path_sampling::bounce_dimensions : 0;
                const auto raw = kind == sowilo::SamplerKind::Independent ? reference.next_u32()
                                                                          : sowilo::sampling::sobol_word(seed, p, s, d);
                const auto expected = static_cast<float>(raw >> 8u) * 0x1p-24f;
                check(actual >= 0.f && actual < 1.f, "random number outside [0,1)");
                check(std::bit_cast<std::uint32_t>(actual) == std::bit_cast<std::uint32_t>(expected),
                      "host/device sampler mismatch");
                if (d >= 2 && pos == 0)
                    check(all_raw[(p * samples + s) * 4 + k] == raw,
                          "bounce source selection must retain all 32 bits of its existing draw");
            }
        }
    require(output.upload(std::vector<float>(all.size(), -1.f)));
    require(raw_output.upload(std::vector<std::uint32_t>(all_raw.size(), 0u)));
    // Reordered batches model preview cadence and use a different group shape.
    dispatch(5, 8, ThreadgroupSize::two(7, 1));
    dispatch(0, 5, ThreadgroupSize::two(1, 5));
    check(require(output.download()) == all, "batch order or dispatch group changed samples");
    check(require(raw_output.download()) == all_raw, "batch order or dispatch group changed raw source draws");

    auto sums = require(device.create_buffer<float>(std::vector<float>(pixels, 0.f)));
    Kernel1D accumulate = [prepared](BufferReadWrite<float> sums, Uniform<uint2> batch) {
        const auto p = dispatch_id().x;
        const auto b = batch.value();
        Var<float> total = sums.read(p);
        for_(extract<1>(b), [&](UInt s) {
            auto rng = prepared.create(p, UInt{extract<0>(b) + s});
            total.store(total.load() + (rng.next_1d()));
        });
        sums.write(p, total.load());
    };
    const auto accumulate_pipeline = require(device.compile(accumulate));
    auto add_batch = [&](std::uint32_t first, std::uint32_t count) {
        CommandEncoder commands;
        require(commands.update(batch, uint2{first, count}));
        require(commands.dispatch(accumulate_pipeline(sums, batch), pixels));
        require(require(device.submit(std::move(commands))).wait());
    };
    add_batch(0, samples);
    const auto one_batch = require(sums.download());
    require(sums.upload(std::vector<float>(pixels, 0.f)));
    add_batch(0, 5);
    add_batch(5, 8);
    check(require(sums.download()) == one_batch, "batching changed sequential FP32 sums");
    for (std::uint32_t p = 0; p != pixels; ++p) {
        float expected = 0;
        for (std::uint32_t s = 0; s != samples; ++s) {
            sowilo::sampling::Pcg32 rng{static_cast<std::uint32_t>(seed), p, s, static_cast<std::uint32_t>(seed >> 32)};
            const auto raw =
                kind == sowilo::SamplerKind::Independent ? rng.next_u32() : sowilo::sampling::sobol_word(seed, p, s, 0);
            expected += static_cast<float>(raw >> 8u) * 0x1p-24f;
        }
        check(one_batch[p] == expected, "device sample sum differs from CPU sequence");
    }
}
void sobol_sequence(Device &device) {
    constexpr std::uint64_t seed = 0x12345678deadbeefull;
    constexpr std::array<std::uint32_t, 13> sample_indices{
        0u, 1u, 2u, 15u, 16u, 511u, 512u, 65535u, 65536u, 0x40000000u, 0x80000000u, 0x80000001u, 0xffffffffu};
    constexpr unsigned samples = sample_indices.size(), dimensions = sowilo::sampling::sobol_dimensions + 9;
    const auto prepared = sowilo::prepare_sampler(device, sowilo::SamplerKind::Sobol, seed);
    auto indices = require(device.create_buffer<std::uint32_t>(sample_indices));
    auto output = device.create_buffer<std::uint32_t>(samples * dimensions);
    Kernel1D kernel = [=](BufferRead<std::uint32_t> indices, BufferWrite<std::uint32_t> out) {
        const auto row = dispatch_id().x;
        auto rng = prepared.create(UInt{7u}, indices.read(row));
        for_(dimensions, [&](UInt d) { out.write(row * dimensions + d, rng.next_raw()); });
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(indices, output), samples));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned s = 0; s < samples; ++s)
        for (unsigned d = 0; d < dimensions; ++d)
            check(values[s * dimensions + d] == sowilo::sampling::sobol_word(seed, 7, sample_indices[s], d),
                  "Sobol host/device mismatch including fallback dimensions");
    check(sowilo::sampling::sobol_word(seed, 7, 0, 0) !=
              sowilo::sampling::sobol_word(static_cast<std::uint32_t>(seed), 7, 0, 0),
          "Sobol seed high bits ignored");
    check((sowilo::sampling::sobol_word(seed, 7, 0, 0) ^ sowilo::sampling::sobol_word(seed, 7, 1, 0)) == 0x80000000u,
          "Sobol first dimension direction");
}
void cutout_sequences(Device &device, sowilo::SamplerKind kind) {
    constexpr std::uint64_t seed = 0x12345678deadbeefull;
    constexpr unsigned samples = 32, bounces = 4;
    const auto prepared = sowilo::prepare_sampler(device, kind, seed);
    auto output = device.create_buffer<std::uint32_t>(samples * bounces * 4);
    Kernel1D kernel = [prepared, bounces](BufferWrite<std::uint32_t> out) {
        const auto sample = dispatch_id().x;
        auto rng = prepared.create(UInt{7u}, sample);
        for_(bounces, [&](UInt bounce) {
            const auto draws = sowilo::path_sampling::sample_bounce(rng, true);
            const auto base = (sample * bounces + bounce) * 4u;
            out.write(base, draws.selection_raw);
            out.write(base + 1u, draws.cutout_raw.load());
            out.write(base + 2u, draws.shadow_cutout_raw.load());
            out.write(base + 3u, rng.next_raw());
        });
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), samples));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned sample = 0; sample < samples; ++sample) {
        sowilo::sampling::Pcg32 pcg{static_cast<std::uint32_t>(seed), 7, sample,
                                    static_cast<std::uint32_t>(seed >> 32)};
        unsigned dimension = 0;
        auto next = [&] {
            const auto d = dimension++;
            return kind == sowilo::SamplerKind::Independent ? pcg.next_u32()
                                                            : sowilo::sampling::sobol_word(seed, 7, sample, d);
        };
        for (unsigned bounce = 0; bounce < bounces; ++bounce) {
            const auto *draws = &actual[(sample * bounces + bounce) * 4];
            check(draws[0] == next(), "cutout scene source selection draw");
            for (unsigned i = 1; i < sowilo::path_sampling::bounce_dimensions; ++i) (void)next();
            check(draws[1] == next(), "primary cutout seed has its own dimension");
            check(draws[2] == next(), "shadow cutout seed has its own dimension");
            check(draws[3] == next(), "cutout seeds preserve subsequent draws");
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        vectors();
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        invalid_modes(device);
        device_sequence(device, sowilo::SamplerKind::Independent, 0xdeadbeefull);
        device_sequence(device, sowilo::SamplerKind::Independent, 0x12345678deadbeefull);
        device_sequence(device, sowilo::SamplerKind::Sobol, 0x12345678deadbeefull);
        sobol_sequence(device);
        cutout_sequences(device, sowilo::SamplerKind::Independent);
        cutout_sequences(device, sowilo::SamplerKind::Sobol);
        std::cout
            << "PCG vectors, Independent/Sobol host/device sequences, path dimensions and batch/group invariance passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
