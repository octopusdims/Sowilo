#include "texture/mip_rows.hpp"
#include "mip_reference.hpp"
#include "texture/encoding.hpp"
#include <bit>
#include <iostream>
#include <random>
#include <vector>

using namespace sowilo;
int main() {
    std::mt19937 random(29);
    for (auto width : {1u, 2u, 3u, 4u, 5u, 7u, 16u, 31u, 64u, 257u})
        for (auto height : {1u, 2u, 3u, 4u, 5u, 7u, 16u, 33u, 65u, 129u})
            for (unsigned kind = 0; kind < 5; ++kind) {
                RgbaPixels source{width, height, std::vector<float>(std::size_t(width) * height * 4)};
                std::vector<std::uint32_t> packed(std::size_t(width) * height);
                for (std::size_t p = 0; p < packed.size(); ++p) {
                    packed[p] = random();
                    for (unsigned c = 0; c < 4; ++c) {
                        const float v = kind == 4 ? (random() & 0xffffffu) / float(0xffffffu)
                                                  : decode_byte(packed[p] >> (c * 8), c < 3 && (kind & 1));
                        source.pixels[p * 4 + c] = c == 3 && kind < 2 ? 1.f : v;
                    }
                }
                auto expected = build_mip_chain(source);
                std::vector<std::uint32_t> next_row(expected.size());
                MipRows stream(width, height);
                stream.run(
                    [&](std::uint32_t y, std::span<float> out) {
                        // Exercise direct packed decoding as well as float input.
                        for (std::size_t x = 0; x < width; ++x)
                            for (unsigned c = 0; c < 4; ++c)
                                out[x * 4 + c] = kind == 4 ? source.pixels[(std::size_t(y) * width + x) * 4 + c]
                                                 : c == 3 && kind < 2
                                                     ? 1.f
                                                     : decode_byte(packed[std::size_t(y) * width + x] >> (c * 8),
                                                                   c < 3 && (kind & 1));
                    },
                    [&](unsigned level, std::uint32_t y, std::span<const float> row) {
                        if (next_row[level]++ != y) throw std::runtime_error("row repeated or skipped");
                        const auto *reference = expected[level].pixels.data() + std::size_t(y) * row.size();
                        for (std::size_t i = 0; i < row.size(); ++i) {
                            if (std::bit_cast<std::uint32_t>(row[i]) != std::bit_cast<std::uint32_t>(reference[i])) {
                                std::cerr << width << 'x' << height << " kind=" << kind << " level=" << level
                                          << " y=" << y << " channel=" << i << '\n';
                                throw std::runtime_error("mip float bits changed");
                            }
                            const bool srgb = (kind & 1) && i % 4 != 3;
                            if (byte_quantizer(srgb)(row[i]) != encode_byte(reference[i], srgb))
                                throw std::runtime_error("mip encoded byte changed");
                        }
                    });
                for (unsigned i = 0; i < expected.size(); ++i)
                    if (next_row[i] != expected[i].height) throw std::runtime_error("missing mip rows");
            }
    std::cout << "500 images: every mip float bit and encoded byte matches the full-chain reference\n";
}
