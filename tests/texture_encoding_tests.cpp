#include "texture/encoding.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace sowilo;
static void check(float value, bool srgb) {
    const auto expected = encode_byte(value, srgb), actual = byte_quantizer(srgb)(value);
    if (actual != expected) {
        std::cerr << "encoding mismatch: srgb=" << srgb << " bits=" << std::hex
                  << std::bit_cast<std::uint32_t>(value) << std::dec
                  << " expected=" << expected << " actual=" << actual << '\n';
        throw std::runtime_error("inexact byte quantization");
    }
}
int main(int argc, char **argv) {
    bool exhaustive = false, benchmark = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option{argv[i]};
        if (option == "--exhaustive") exhaustive = true;
        else if (option == "--benchmark") benchmark = true;
        else throw std::invalid_argument("unknown encoding test option");
    }
    for (bool srgb : {false, true}) {
        const auto &q = byte_quantizer(srgb);
        for (float value : {0.f, -0.f, -1.f, 1.f, 2.f, .0031308f, .04045f}) check(value, srgb);
        for (auto threshold : q.thresholds())
            for (int delta = -8; delta <= 8; ++delta)
                check(std::bit_cast<float>(threshold + delta), srgb);
        // Values below the first transition are in the linear segment and
        // round to zero. Check every exponent and the last 65536 such values.
        for (std::uint32_t bits = 0; bits < q.thresholds()[0]; bits += 65536)
            check(std::bit_cast<float>(bits), srgb);
        for (auto bits = q.thresholds()[0] - 65536; bits < q.thresholds()[0]; ++bits)
            check(std::bit_cast<float>(bits), srgb);
        if (exhaustive) {
            for (auto bits = q.thresholds()[0]; bits <= 0x3f800000u; ++bits)
                check(std::bit_cast<float>(bits), srgb);
            std::cout << (srgb ? "sRGB" : "linear") << ": "
                      << (0x3f800001u - q.thresholds()[0]) << " nonzero float32 inputs exact\n";
        }
    }
    if (!benchmark) return 0;
    // Benchmark uniformly distributed linear values separately from correctness
    // checks. The checksum keeps both throughput loops observable.
    std::mt19937 rng(7);
    std::vector<float> values(1u << 20);
    for (auto &v : values) v = (rng() & 0xffffffu) / float(0xffffffu);
    for (bool srgb : {false, true}) {
        std::uint64_t sums[2]{};
        for (int kind = 0; kind < 2; ++kind) {
            const auto start = std::chrono::steady_clock::now();
            const auto &q = byte_quantizer(srgb);
            for (int repeat = 0; repeat < 16; ++repeat)
                for (float v : values) sums[kind] += kind ? q(v) : encode_byte(v, srgb);
            const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::cout << "srgb=" << srgb << " fast=" << kind << " Mchannel/s="
                      << values.size()*16/seconds/1e6 << " checksum=" << sums[kind] << '\n';
        }
        if (sums[0] != sums[1]) throw std::runtime_error("throughput checksum mismatch");
    }
}
