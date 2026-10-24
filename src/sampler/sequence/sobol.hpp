#pragma once
#include "sampler/sequence/sobol_directions.hpp"
#include <array>
#include <cstdint>
#include <runes/dsl.hpp>
#include <runes/runtime.hpp>

namespace sowilo::sampling {
inline constexpr unsigned sobol_dimensions = 128;
// Primitive polynomials and initial direction numerators for the first
// 32 Sobol dimensions. Dimension zero is van der Corput.
inline constexpr auto sobol_directions = [] {
    struct Seed {
        unsigned degree, a;
        std::array<std::uint32_t, 7> m;
    };
    constexpr std::array<Seed, 31> seeds{{{1, 0, {1}},
                                          {2, 1, {1, 3}},
                                          {3, 1, {1, 3, 1}},
                                          {3, 2, {1, 1, 1}},
                                          {4, 1, {1, 1, 3, 3}},
                                          {4, 4, {1, 3, 5, 13}},
                                          {5, 2, {1, 1, 5, 5, 17}},
                                          {5, 4, {1, 1, 5, 5, 5}},
                                          {5, 7, {1, 1, 7, 11, 19}},
                                          {5, 11, {1, 1, 5, 1, 1}},
                                          {5, 13, {1, 1, 1, 3, 11}},
                                          {5, 14, {1, 3, 5, 5, 31}},
                                          {6, 1, {1, 3, 3, 9, 7, 49}},
                                          {6, 13, {1, 1, 1, 15, 21, 21}},
                                          {6, 16, {1, 3, 1, 13, 27, 49}},
                                          {6, 19, {1, 1, 1, 15, 7, 5}},
                                          {6, 22, {1, 3, 1, 15, 13, 25}},
                                          {6, 25, {1, 1, 5, 5, 19, 61}},
                                          {7, 1, {1, 3, 7, 11, 23, 15, 103}},
                                          {7, 4, {1, 3, 7, 13, 13, 15, 69}},
                                          {7, 7, {1, 1, 3, 13, 7, 35, 63}},
                                          {7, 8, {1, 3, 5, 9, 1, 25, 53}},
                                          {7, 14, {1, 3, 1, 13, 9, 35, 107}},
                                          {7, 19, {1, 3, 1, 5, 27, 61, 31}},
                                          {7, 21, {1, 1, 5, 11, 19, 41, 61}},
                                          {7, 28, {1, 3, 5, 3, 3, 13, 69}},
                                          {7, 31, {1, 1, 7, 13, 1, 19, 1}},
                                          {7, 32, {1, 3, 7, 5, 13, 19, 59}},
                                          {7, 37, {1, 1, 3, 9, 25, 29, 41}},
                                          {7, 41, {1, 3, 5, 13, 23, 1, 55}},
                                          {7, 42, {1, 3, 7, 3, 13, 59, 17}}}};
    std::array<std::uint32_t, sobol_dimensions * 32> table{};
    for (unsigned bit = 0; bit < 32; ++bit) table[bit] = 1u << (31 - bit);
    for (unsigned d = 1; d < 32; ++d) {
        const auto &s = seeds[d - 1];
        auto *v = table.data() + d * 32;
        for (unsigned bit = 1; bit <= s.degree; ++bit) v[bit - 1] = s.m[bit - 1] << (32 - bit);
        for (unsigned bit = s.degree + 1; bit <= 32; ++bit) {
            auto value = v[bit - s.degree - 1] ^ (v[bit - s.degree - 1] >> s.degree);
            for (unsigned k = 1; k < s.degree; ++k)
                if ((s.a >> (s.degree - 1 - k)) & 1u) value ^= v[bit - k - 1];
            v[bit - 1] = value;
        }
    }
    for (unsigned i = 0; i < detail::additional_sobol_directions.size(); ++i)
        table[32 * 32 + i] = detail::additional_sobol_directions[i];
    return table;
}();
template <typename U> auto sobol_hash(U a, U b, U c, U d) {
    const auto h0 = (a ^ 2166136261u) * 16777619u;
    const auto h1 = (h0 ^ b) * 16777619u;
    const auto h2 = (h1 ^ c) * 16777619u;
    const auto h3 = (h2 ^ d) * 16777619u;
    const auto h4 = (h3 ^ (h3 >> 16u)) * 0x7feb352du;
    const auto h5 = (h4 ^ (h4 >> 15u)) * 0x846ca68bu;
    return h5 ^ (h5 >> 16u);
}
inline std::uint32_t sobol_word(std::uint64_t seed, std::uint32_t pixel, std::uint32_t sample,
                                std::uint32_t dimension) {
    const auto lo = static_cast<std::uint32_t>(seed), hi = static_cast<std::uint32_t>(seed >> 32);
    if (dimension >= sobol_dimensions) return sobol_hash(pixel, sample, dimension, lo ^ hi);
    auto word = sobol_hash(pixel, dimension, lo, hi);
    for (unsigned bit = 0; bit < 32; ++bit)
        if ((sample >> bit) & 1u) word ^= sobol_directions[dimension * 32 + bit];
    return word;
}
} // namespace sowilo::sampling

namespace sowilo::dsl {

class SobolSampler {
    runes::Var<std::uint32_t> seed_, pixel_, sample_, dimension_{0u};
    std::uint32_t high_;
    runes::ImmutableBuffer<std::uint32_t> directions_;

  public:
    SobolSampler(runes::UInt seed, runes::UInt pixel, runes::UInt sample, std::uint32_t high,
                 runes::ImmutableBuffer<std::uint32_t> directions)
        : seed_{seed}, pixel_{pixel}, sample_{sample}, high_{high}, directions_{directions} {}

    [[nodiscard]] runes::UInt next_raw() {
        using namespace runes;
        Var<std::uint32_t> word = 0u;
        if_else(
            dimension_.load() < sampling::sobol_dimensions,
            [&] {
                word.store(sampling::sobol_hash(pixel_.load(), dimension_.load(), seed_.load(), UInt{high_}));
                for_(0u, 32u, 1u, [&](UInt bit) {
                    if_(((sample_.load() >> bit) & 1u) != 0u,
                        [&] { word.store(word.load() ^ directions_->read(dimension_.load() * 32u + bit)); });
                });
            },
            [&] {
                word.store(
                    sampling::sobol_hash(pixel_.load(), sample_.load(), dimension_.load(), UInt{seed_.load() ^ high_}));
            });
        dimension_.store(dimension_.load() + 1u);
        return word.load();
    }
};

} // namespace sowilo::dsl
